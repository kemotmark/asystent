import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from models import FragmentDokumentu

class HybridRetriever:
    def __init__(self, model_name: str = "sdadas/mmlw-retrieval-roberta-base"):
        self.model = SentenceTransformer(model_name)
        self.fragmenty: list[FragmentDokumentu] = []
        self.wektory: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    @staticmethod
    def _tokenizuj(tekst: str) -> list[str]:
        # Prosta tokenizacja dla języka polskiego (małe litery, same słowa i cyfry)
        return re.findall(r"\w+", tekst.lower())

    def indeksuj(self, fragmenty: list[FragmentDokumentu]) -> None:
        """Tworzy indeks wektorowy oraz indeks BM25."""
        self.fragmenty = fragmenty
        if not fragmenty:
            return

        teksty = [f.tresc for f in fragmenty]

        # 1. Indeks semantyczny (gęste wektory)
        self.wektory = self.model.encode(teksty, normalize_embeddings=True)

        # 2. Indeks BM25 (słowa kluczowe)
        stokenizowane = [self._tokenizuj(t) for t in teksty]
        self.bm25 = BM25Okapi(stokenizowane)

    def szukaj(self, zapytanie: str, top_k: int = 5, waga_semantyczna: float = 0.5) -> list[FragmentDokumentu]:
        """Łączy wyniki BM25 i wyszukiwania semantycznego metodą RRF."""
        if not self.fragmenty or self.wektory is None or self.bm25 is None:
            return []

        # --- A. Wyszukiwanie semantyczne ---
        wektor_pytania = self.model.encode([zapytanie], normalize_embeddings=True)[0]
        wyniki_sem = np.dot(self.wektory, wektor_pytania)
        ranking_sem = np.argsort(wyniki_sem)[::-1]  # Indeksy od najlepszego

        # --- B. Wyszukiwanie BM25 ---
        tokeny_pytania = self._tokenizuj(zapytanie)
        wyniki_bm25 = self.bm25.get_scores(tokeny_pytania)
        ranking_bm25 = np.argsort(wyniki_bm25)[::-1]

        # --- C. Fuzja rankingów (RRF) ---
        k_rrf = 60  # Standardowa stała wygładzająca w RRF
        waga_bm25 = 1.0 - waga_semantyczna
        wyniki_koncowe: dict[int, float] = {}

        for pozycja, idx in enumerate(ranking_sem):
            wyniki_koncowe[idx] = wyniki_koncowe.get(idx, 0.0) + waga_semantyczna * (1.0 / (k_rrf + pozycja + 1))

        for pozycja, idx in enumerate(ranking_bm25):
            # Dodajemy punkty BM25 tylko, jeśli faktycznie znaleziono jakieś słowo kluczowe
            if wyniki_bm25[idx] > 0:
                wyniki_koncowe[idx] = wyniki_koncowe.get(idx, 0.0) + waga_bm25 * (1.0 / (k_rrf + pozycja + 1))

        # Sortujemy po łącznym wyniku
        posortowane_indeksy = sorted(wyniki_koncowe.keys(), key=lambda i: wyniki_koncowe[i], reverse=True)[:top_k]

        rezultaty: list[FragmentDokumentu] = []
        for idx in posortowane_indeksy:
            frag = self.fragmenty[idx]
            rezultaty.append(
                FragmentDokumentu(
                    zrodlo=frag.zrodlo,
                    tresc=frag.tresc,
                    wynik=round(wyniki_koncowe[idx], 4)
                )
            )
        return rezultaty
