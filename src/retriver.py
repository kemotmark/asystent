import hashlib
import os
import pickle
import re
import numpy as np
from huggingface_hub import snapshot_download
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from src.models import FragmentDokumentu


DEFAULT_MODEL_REPO = "sdadas/mmlw-retrieval-roberta-base"


class HybridRetriever:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_REPO,
        sciezka_indeksu: str = "indeks_bazy.pkl",
        model_folder: str | None = None,
    ):
        self.model_name = model_name
        self.sciezka_indeksu = sciezka_indeksu
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.model_path = os.path.abspath(
            model_folder or os.path.join(project_root, "model", model_name.rsplit("/", 1)[-1])
        )

        required_model_files = ("config.json", "modules.json")
        model_is_ready = os.path.isdir(self.model_path) and all(
            os.path.isfile(os.path.join(self.model_path, nazwa))
            for nazwa in required_model_files
        )
        if not model_is_ready:
            os.makedirs(self.model_path, exist_ok=True)
            snapshot_download(
                repo_id=model_name,
                local_dir=self.model_path,
                local_dir_use_symlinks=False,
            )

        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.model = SentenceTransformer(
            self.model_path,
            local_files_only=True,
        )
        self.fragmenty: list[FragmentDokumentu] = []
        self.wektory: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None
        self.aktualny_hash: str = ""

    @staticmethod
    def _tokenizuj(tekst: str) -> list[str]:
        # Zachowujemy teĹĽ znak Â§ oraz liczby, ĹĽeby BM25 Ĺ›wietnie Ĺ‚apaĹ‚ paragrafy!
        return re.findall(r"Â§|\w+", tekst.lower())

    @staticmethod
    def oblicz_hash_folderu(sciezka_folderu: str) -> str:
        """Tworzy unikalny odcisk palca na podstawie nazw plikĂłw, ich rozmiaru i daty modyfikacji."""
        hasher = hashlib.sha256()
        if not os.path.exists(sciezka_folderu):
            return ""
        sciezki = []
        for katalog, _, nazwy in os.walk(sciezka_folderu):
            for nazwa in nazwy:
                if nazwa.startswith("~$"):
                    continue
                if os.path.splitext(nazwa)[1].lower() not in (".doc", ".docx", ".pdf"):
                    continue
                sciezki.append(os.path.join(katalog, nazwa))

        for pelna_sciezka in sorted(sciezki):
            stat = os.stat(pelna_sciezka)
            relatywna = os.path.relpath(pelna_sciezka, sciezka_folderu).replace(os.sep, "/")
            hasher.update(f"{relatywna}:{stat.st_size}:{stat.st_mtime}".encode("utf-8"))
        return hasher.hexdigest()

    def zapisz_na_dysk(self) -> None:
        dane = {
            "hash": self.aktualny_hash,
            "model_name": self.model_name,
            "fragmenty": self.fragmenty,
            "wektory": self.wektory,
            "bm25": self.bm25,
        }
        with open(self.sciezka_indeksu, "wb") as f:
            pickle.dump(dane, f)

    def wczytaj_z_dysku(self, oczekiwany_hash: str) -> bool:
        """PrĂłbuje wczytaÄ‡ gotowy indeks z dysku. Zwraca True, jeĹ›li indeks jest aktualny."""
        if not os.path.exists(self.sciezka_indeksu):
            return False
        try:
            with open(self.sciezka_indeksu, "rb") as f:
                dane = pickle.load(f)

            if dane.get("hash") == oczekiwany_hash and dane.get("model_name") == self.model_name:
                self.aktualny_hash = oczekiwany_hash
                self.fragmenty = dane["fragmenty"]
                self.wektory = dane["wektory"]
                self.bm25 = dane["bm25"]
                return True
        except Exception:
            return False
        return False

    def indeksuj(self, fragmenty: list[FragmentDokumentu], hash_folderu: str = "") -> None:
        """Buduje indeks wektorowy i BM25, a nastÄ™pnie zapisuje go na dysk."""
        self.fragmenty = fragmenty
        self.aktualny_hash = hash_folderu

        if not fragmenty:
            self.wektory = None
            self.bm25 = None
            return

        teksty = [f.tresc for f in fragmenty]

        # 1. Indeks semantyczny
        self.wektory = self.model.encode(teksty, normalize_embeddings=True)

        # 2. Indeks BM25
        stokenizowane = [self._tokenizuj(t) for t in teksty]
        self.bm25 = BM25Okapi(stokenizowane)

        # 3. Zapis na dysk
        self.zapisz_na_dysk()

    def szukaj(self, zapytanie: str, top_k: int = 5, waga_semantyczna: float = 0.5) -> list[FragmentDokumentu]:
        if not self.fragmenty or self.wektory is None or self.bm25 is None:
            return []

        wektor_pytania = self.model.encode([zapytanie], normalize_embeddings=True)[0]
        wyniki_sem = np.dot(self.wektory, wektor_pytania)
        ranking_sem = np.argsort(wyniki_sem)[::-1]

        tokeny_pytania = self._tokenizuj(zapytanie)
        wyniki_bm25 = self.bm25.get_scores(tokeny_pytania)
        ranking_bm25 = np.argsort(wyniki_bm25)[::-1]

        k_rrf = 60
        waga_bm25 = 1.0 - waga_semantyczna
        wyniki_koncowe: dict[int, float] = {}

        for pozycja, idx in enumerate(ranking_sem):
            wyniki_koncowe[idx] = wyniki_koncowe.get(idx, 0.0) + waga_semantyczna * (1.0 / (k_rrf + pozycja + 1))

        for pozycja, idx in enumerate(ranking_bm25):
            if wyniki_bm25[idx] > 0:
                wyniki_koncowe[idx] = wyniki_koncowe.get(idx, 0.0) + waga_bm25 * (1.0 / (k_rrf + pozycja + 1))

        posortowane_indeksy = sorted(wyniki_koncowe.keys(), key=lambda i: wyniki_koncowe[i], reverse=True)[:top_k]

        return [
            FragmentDokumentu(
                zrodlo=self.fragmenty[idx].zrodlo,
                tresc=self.fragmenty[idx].tresc,
                wynik=round(wyniki_koncowe[idx], 4),
            )
            for idx in posortowane_indeksy
        ]
