import glob
import os
import re
from docx import Document
from src.models import FragmentDokumentu


class DocxLoader:
    def __init__(self, max_znakow: int = 1000, zakladka: int = 150):
        self.max_znakow = max_znakow
        self.zakladka = zakladka

        # Wzorce wykrywające strukturę polskich zarządzeń i regulaminów
        self.re_rozdzial = re.compile(
            r"^(ROZDZIAŁ|DZIAŁ|CZĘŚĆ)\s+([IVXLCDM]+|\d+)\b.*", re.IGNORECASE
        )
        self.re_paragraf = re.compile(
            r"^(§\s*\d+[a-z]?\.?|Paragraf\s+\d+)\b.*", re.IGNORECASE
        )

    def wczytaj_caly_tekst(self, sciezka_pliku: str) -> str:
        """Zwraca pełny tekst pliku .docx do podglądu w edytorze."""
        if not os.path.exists(sciezka_pliku):
            return "Nie znaleziono pliku na dysku."

        doc = Document(sciezka_pliku)
        linie = []
        for akapit in doc.paragraphs:
            if akapit.text.strip():
                linie.append(akapit.text.strip())

        for tabela in doc.tables:
            linie.append("\n--- TABELA ---")
            for wiersz in tabela.rows:
                wiersz_tekst = " | ".join(k.text.strip() for k in wiersz.cells if k.text.strip())
                if wiersz_tekst:
                    linie.append(wiersz_tekst)

        return "\n\n".join(linie)

   
    def _podziel_dlugi_tekst(self, tekst: str) -> list[str]:
        """Dzieli bardzo długie bloki tekstu z zachowaniem zakładki (overlap), nie tnąc w pół zdania."""
        if len(tekst) <= self.max_znakow:
            return [tekst]

        kawalki = []
        start = 0
        while start < len(tekst):
            koniec = start + self.max_znakow
            if koniec < len(tekst):
                # Szukamy końca zdania lub spacji, żeby nie uciąć słowa
                ostatnia_kropka = tekst.rfind(". ", start, koniec)
                if ostatnia_kropka > start + (self.max_znakow // 2):
                    koniec = ostatnia_kropka + 1
                else:
                    ostatnia_spacja = tekst.rfind(" ", start, koniec)
                    if ostatnia_spacja > start:
                        koniec = ostatnia_spacja

            kawalki.append(tekst[start:koniec].strip())
            start = koniec - self.zakladka
            if start >= len(tekst) - self.zakladka:
                break
        return kawalki

    def wczytaj_plik(self, sciezka_pliku: str) -> list[FragmentDokumentu]:
        doc = Document(sciezka_pliku)
        nazwa_pliku = os.path.basename(sciezka_pliku)
        akapity = [p.text.strip() for p in doc.paragraphs if p.text.strip()]

        if not akapity:
            return []

        # 1. Wyciągamy tytuł zarządzenia (zazwyczaj pierwsze 1-2 niepuste linie dokumentu)
        tytul_dokumentu = akapity[0]
        if len(akapity) > 1 and len(tytul_dokumentu) < 60 and not self.re_paragraf.match(akapity[1]):
            tytul_dokumentu += f" – {akapity[1]}"

        aktualny_rozdzial = ""
        aktualny_paragraf = ""
        bufor_sekcji: list[str] = []
        fragmenty: list[FragmentDokumentu] = []

        def zapisz_bufor():
            if not bufor_sekcji:
                return
            tresc_sekcji = "\n".join(bufor_sekcji).strip()
            # Doklejamy nagłówek hierarchiczny do każdego fragmentu!
            naglowek_czesci = [f"Dokument: {tytul_dokumentu}"]
            if aktualny_rozdzial:
                naglowek_czesci.append(aktualny_rozdzial)
            if aktualny_paragraf:
                naglowek_czesci.append(aktualny_paragraf)

            prefiks = " | ".join(naglowek_czesci)

            for kawalek in self._podziel_dlugi_tekst(tresc_sekcji):
                pelny_tekst = f"[{prefiks}]\n{kawalek}"
                fragmenty.append(FragmentDokumentu(zrodlo=nazwa_pliku, tresc=pelny_tekst))
            bufor_sekcji.clear()

        # 2. Przechodzimy linia po linii, śledząc Rozdziały i Paragrafy (§)
        for linia in akapity:
            if self.re_rozdzial.match(linia):
                zapisz_bufor()
                aktualny_rozdzial = linia
                aktualny_paragraf = ""  # Nowy rozdział resetuje paragraf
            elif self.re_paragraf.match(linia):
                zapisz_bufor()
                aktualny_paragraf = linia
            else:
                bufor_sekcji.append(linia)

        zapisz_bufor()  # Zapisujemy ostatnią sekcję po pętli

        # 3. Tabele z dokumentu (również z kontekstem tytułu)
        for tabela in doc.tables:
            for wiersz in tabela.rows:
                wiersz_tekst = " | ".join(k.text.strip() for k in wiersz.cells if k.text.strip())
                if len(wiersz_tekst) >= 20:
                    fragmenty.append(
                        FragmentDokumentu(
                            zrodlo=nazwa_pliku,
                            tresc=f"[Dokument: {tytul_dokumentu} | Tabela]\n{wiersz_tekst}",
                        )
                    )

        return fragmenty

    def wczytaj_folder(self, sciezka_folderu: str) -> list[FragmentDokumentu]:
        wszystkie_fragmenty: list[FragmentDokumentu] = []
        wzorzec = os.path.join(sciezka_folderu, "*.docx")

        for plik in sorted(glob.glob(wzorzec)):
            if os.path.basename(plik).startswith("~$"):
                continue
            wszystkie_fragmenty.extend(self.wczytaj_plik(plik))

        return wszystkie_fragmenty
