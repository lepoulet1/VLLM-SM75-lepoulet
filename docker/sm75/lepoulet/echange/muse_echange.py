"""Echange rapide entre 2 cartes sans NVLink (voir muse_echange.cu). MUSE_ECHANGE=1 l'active ; tout cas non prevu garde l'echange de vLLM."""
import ctypes as ct, mmap, os
from pathlib import Path
import torch
import torch.distributed as dist

SEUIL = 256 * 1024  # au-dela : par la memoire du serveur
_lib = None


def _charger():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(__file__).with_name("libmuseechange.so")))
        for n in ("meta", "compte", "ram"):
            getattr(_lib, "muse_taille_" + n).restype = ct.c_size_t
        _lib.muse_max.restype = ct.c_size_t
        _lib.muse_zero.argtypes = [ct.c_void_p, ct.c_size_t]
        _lib.muse_enregistrer.argtypes = [ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_void_p)]
        _lib.muse_somme.argtypes = [ct.c_void_p] * 2 + [ct.c_size_t] + [ct.c_void_p] * 5 + [ct.c_size_t, ct.c_void_p]
    return _lib


def _ok(code, quoi):
    if code:
        raise RuntimeError(f"MUSE echange : {quoi}, erreur CUDA {code}")


class Echange:
    def __init__(self, groupe, carte, creer_tampon):
        """creer_tampon(taille) -> adresses du tampon de chaque rang (CUDA IPC)."""
        lib = _charger()
        self.rang = dist.get_rank(group=groupe)
        with torch.cuda.device(carte):
            taille = lib.muse_taille_meta()
            metas = creer_tampon(taille)
            _ok(lib.muse_zero(metas[self.rang], taille), "mise a zero")
            self.compte = torch.zeros(lib.muse_taille_compte() // 4, dtype=torch.int32, device=carte)
            n = lib.muse_taille_ram()
            nom = [f"/dev/shm/muse-echange-{os.getpid()}-{id(self):x}"] if self.rang == 0 else [None]
            dist.broadcast_object_list(nom, src=dist.get_global_rank(groupe, 0), group=groupe)
            if self.rang == 0:
                fd = os.open(nom[0], os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                os.posix_fallocate(fd, 0, 2 * n)
            dist.barrier(group=groupe)
            if self.rang:
                fd = os.open(nom[0], os.O_RDWR)
            self.carte_ram = mmap.mmap(fd, 2 * n)
            os.close(fd)
            hote = ct.addressof(ct.c_char.from_buffer(self.carte_ram))
            ct.memset(hote + self.rang * n, 0, n)
            vue = ct.c_void_p()
            _ok(lib.muse_enregistrer(hote, 2 * n, ct.byref(vue)), "memoire du serveur")
            dist.barrier(group=groupe)
            if self.rang == 0:
                os.unlink(nom[0])
            self.args = (metas[self.rang], metas[1 - self.rang], self.compte.data_ptr(), vue.value + self.rang * n, vue.value + (1 - self.rang) * n, SEUIL)
        self.max = lib.muse_max()

    def convient(self, x):
        n = x.numel() * 2
        return x.dtype == torch.float16 and 0 < n <= self.max and n % 16 == 0 and x.is_contiguous() and x.data_ptr() % 16 == 0

    def somme(self, x):
        y = torch.empty_like(x)
        _ok(_lib.muse_somme(x.data_ptr(), y.data_ptr(), x.numel() * 2, *self.args, torch.cuda.current_stream().cuda_stream), "somme")
        return y
