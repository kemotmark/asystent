import json
import os
from nicegui import ui, run, events
from src.loader import DocxLoader
from src.retriver import HybridRetriever
from src.llm_client import LocalLLM

FOLDER_DOKUMENTOW = "dokumenty"
os.makedirs(FOLDER_DOKUMENTOW, exist_ok=True)

loader = DocxLoader(max_znakow=1000, zakladka=150)
retriever = HybridRetriever(sciezka_indeksu="indeks_bazy.pkl")
llm = LocalLLM(
    base_url="http://localhost:1234/v1",
    api_key="sk-lm-LSxHkjnv:0SpJM1T0foC0bJxyypfu",
    model="qwen2.5-3b-instruct",
)


def odswiez_indeks(wymus: bool = False) -> tuple[int, str]:
    aktualny_hash = retriever.oblicz_hash_folderu(FOLDER_DOKUMENTOW)
    if not wymus and retriever.wczytaj_z_dysku(aktualny_hash):
        return len(retriever.fragmenty), "wczytano z dysku"

    fragmenty = loader.wczytaj_folder(FOLDER_DOKUMENTOW)
    retriever.indeksuj(fragmenty, hash_folderu=aktualny_hash)
    return len(fragmenty), "przeliczono na nowo"


@ui.page("/")
def strona_glowna():
    ui.add_css("""
        .cm-content { white-space: pre-wrap !important; word-break: break-word !important; }
        .q-drawer--right {
            width: calc(100vw - 300px) !important;
            max-width: calc(100vw - 300px) !important;
        }
        @media (max-width: 1023px) {
            .q-drawer--right {
                width: 100vw !important;
                max-width: 100vw !important;
            }
        }
    """)
    ustawienia = {"waga_semantyczna": 0.6}

    # --- NAGŁÓWEK ---
    with ui.header().classes("bg-slate-800 text-white items-center justify-between px-6"):
        with ui.row().classes("items-center gap-3"):
            ui.icon("find_in_page", size="md")
            ui.label("Lokalny Asystent Zarządzeń (.docx)").classes("text-lg font-bold")
        with ui.row().classes("items-center gap-4"):
            status_label = ui.label("Inicjalizacja...").classes("text-sm text-slate-300")
            ui.button(icon="menu_book", on_click=lambda: prawy_panel.toggle()).props(
                "flat color=white"
            ).tooltip("Pokaż/ukryj podgląd dokumentu")

    # --- PRAWY PANEL (NAKŁADKA OD LEWEGO PANELU DO PRAWEJ KRAWĘDZI EKRANU) ---
    prawy_panel = (
        ui.right_drawer(value=False)
        .classes("bg-slate-50 p-4 border-l shadow-2xl")
        .props("overlay elevated")
    )
    with prawy_panel:
        with ui.row().classes("w-full items-center justify-between mb-2"):
            tytul_podgladu = ui.label("Podgląd dokumentu").classes(
                "font-bold text-slate-800 text-base truncate max-w-4xl"
            )
            ui.button(icon="close", on_click=prawy_panel.hide).props("flat round dense")

        naglowek_sekcji_badge = ui.label("").classes(
            "text-xs bg-amber-100 text-amber-900 p-2 rounded border border-amber-300 w-full mb-2 hidden"
        )

        edytor_podgladu = ui.codemirror(
            value="Kliknij przycisk z nazwą dokumentu w lewym panelu, aby otworzyć podgląd.",
            language="markdown",
            line_wrapping=True,
        ).classes("w-full h-[calc(100vh-150px)] border rounded text-sm")

    async def pokaz_w_edytorze(nazwa_pliku: str, pelny_fragment: str = ""):
        """Otwiera cały dokument w prawym panelu (nakładce), przewija do fragmentu i podświetla go."""
        sciezka = os.path.join(FOLDER_DOKUMENTOW, nazwa_pliku)
        cala_tresc = await run.io_bound(loader.wczytaj_caly_tekst, sciezka)

        naglowek_info = ""
        szukany_tekst = pelny_fragment
        if pelny_fragment.startswith("[") and "]\n" in pelny_fragment:
            naglowek_info, szukany_tekst = pelny_fragment.split("]\n", 1)
            naglowek_info = naglowek_info.lstrip("[")

        tytul_podgladu.set_text(f"📄 {nazwa_pliku}")
        if naglowek_info:
            naglowek_sekcji_badge.set_text(f"Lokalizacja: {naglowek_info}")
            naglowek_sekcji_badge.classes(remove="hidden")
        else:
            naglowek_sekcji_badge.classes(add="hidden")

        edytor_podgladu.value = cala_tresc
        prawy_panel.show()

        if szukany_tekst:
            await ui.context.client.connected()
            pierwsza_linia_do_szukania = szukany_tekst.split("\n")[0].strip()

            js_podswietl = f"""
            setTimeout(() => {{
                const el = document.getElementById('c{edytor_podgladu.id}');
                if (!el) return;
                const cm = el.querySelector('.cm-content');
                if (!cm) return;
                const tekst = {json.dumps(pierwsza_linia_do_szukania)};
                const caly = cm.innerText;
                const idx = caly.indexOf(tekst);
                if (idx !== -1) {{
                    window.find(tekst, false, false, true, false, false, false);
                }}
            }}, 250);
            """
            ui.run_javascript(js_podswietl)
    # --- LEWY PANEL BOCZNY ---
    with ui.left_drawer(value=True).classes("bg-slate-100 p-4 border-r"):
        ui.label("Baza wiedzy").classes("font-bold text-slate-700 mb-2")

        async def obsluz_upload(e: events.UploadEventArguments):
            sciezka = os.path.join(FOLDER_DOKUMENTOW, e.name)
            with open(sciezka, "wb") as f:
                f.write(e.content.read())
            ui.notify(f"Zapisano: {e.name}. Aktualizuję bazę...", type="info")
            liczba, tryb = await run.io_bound(odswiez_indeks, False)
            status_label.set_text(f"Fragmentów: {liczba} ({tryb})")
            ui.notify(f"Gotowe! Baza ma teraz {liczba} fragmentów.", type="positive")

        ui.upload(
            label="Dodaj pliki .docx",
            on_upload=obsluz_upload,
            multiple=True,
            auto_upload=True,
        ).props('accept=".docx" flat bordered').classes("w-full mb-4")

        async def przeladuj_recznie(wymus: bool = True):
            status_label.set_text("Indeksowanie...")
            liczba, tryb = await run.io_bound(odswiez_indeks, wymus)
            status_label.set_text(f"Fragmentów: {liczba} ({tryb})")
            if wymus:
                ui.notify(f"Przeliczono bazę od nowa ({liczba} fragmentów)", type="positive")

        ui.button(
            "Wymuś przeliczenie bazy",
            on_click=lambda: przeladuj_recznie(True),
            icon="refresh",
        ).classes("w-full mb-6")

        ui.separator().classes("mb-4")
        ui.label("Tryb wyszukiwania (Hybrid)").classes("font-bold text-slate-700 mb-1")
        ui.label("0 = dokładne słowa / § (BM25)\n1 = sens pytania (AI)").classes(
            "text-xs text-slate-500 whitespace-pre-line mb-2"
        )

        suwak = ui.slider(min=0.0, max=1.0, step=0.1, value=0.6).bind_value(
            ustawienia, "waga_semantyczna"
        )
        ui.label().bind_text_from(
            suwak,
            "value",
            backward=lambda v: f"Waga AI: {int(v * 100)}% | BM25: {int((1 - v) * 100)}%",
        ).classes("text-xs font-medium text-slate-700 mb-6")

        ui.separator().classes("mb-4")
        ui.label("Podgląd dokumentów (unikaty)").classes("font-bold text-slate-700 mb-2")
        kontener_unikaty_lewy = ui.column().classes("w-full gap-2")
        with kontener_unikaty_lewy:
            ui.label("Brak aktywnego wyszukiwania.").classes("text-xs text-slate-400 italic")

    # --- GŁÓWNY OBSZAR CZATU ---
    with ui.column().classes("w-full max-w-4xl mx-auto p-4 pb-24 gap-4"):
        kontener_czatu = ui.column().classes("w-full gap-4")

        with kontener_czatu:
            with ui.chat_message(name="Asystent", sent=False):
                ui.label(
                    "Cześć! Zadaj pytanie dotyczące Twoich zarządzeń. "
                    "Po lewej stronie pojawią się unikalne przyciski z nazwami dopasowanych plików do podglądu."
                )

    # --- DOLNY PASEK WPISYWANIA PYTANIA ---
    with ui.footer().classes("bg-white border-t p-4"):
        with ui.row().classes("w-full max-w-4xl mx-auto items-center gap-2"):
            pole_pytania = (
                ui.input(placeholder="Wpisz pytanie do zarządzeń...")
                .classes("flex-grow")
                .props("outlined dense")
            )

            async def wyslij_pytanie():
                pytanie = pole_pytania.value.strip()
                if not pytanie:
                    return

                pole_pytania.value = ""
                przycisk_wyslij.disable()

                with kontener_czatu:
                    with ui.chat_message(name="Ty", sent=True):
                        ui.label(pytanie)

                    wiadomosc_ai = ui.chat_message(name="Asystent", sent=False)
                    with wiadomosc_ai:
                        ui.spinner(size="md")

                fragmenty = await run.io_bound(
                    retriever.szukaj,
                    pytanie,
                    4,
                    ustawienia["waga_semantyczna"],
                )

                # --- UNIKALNE PRZYCISKI DO PODGLĄDU W LEWYM PANELU ---
                kontener_unikaty_lewy.clear()
                with kontener_unikaty_lewy:
                    if not fragmenty:
                        ui.label("Nie znaleziono pasujących plików.").classes(
                            "text-xs text-slate-400 italic"
                        )
                    else:
                        unikalne_pliki: dict[str, str] = {}
                        for f in fragmenty:
                            if f.zrodlo not in unikalne_pliki:
                                unikalne_pliki[f.zrodlo] = f.tresc

                        for nazwa_pliku, najlepsza_tresc in unikalne_pliki.items():
                            with ui.button(
                                on_click=lambda _, z=nazwa_pliku, t=najlepsza_tresc: pokaz_w_edytorze(
                                    z, t
                                )
                            ).props("outline no-caps align=between color=primary").classes(
                                "w-full bg-white text-xs px-3 py-2"
                            ).tooltip(nazwa_pliku):
                                ui.label(nazwa_pliku).classes("truncate max-w-[190px] text-left")
                                ui.icon("visibility", size="xs")

                odpowiedz = await run.io_bound(llm.odpowiedz, pytanie, fragmenty)

                wiadomosc_ai.clear()
                with wiadomosc_ai:
                    ui.markdown(odpowiedz)

                    if fragmenty:
                        with ui.expansion(
                            "Pokaż wykorzystane fragmenty (źródła)", icon="source"
                        ).classes("w-full bg-slate-50 text-xs mt-2 border rounded"):
                            for f in fragmenty:
                                with ui.column().classes("p-2 border-b last:border-b-0 w-full"):
                                    ui.label(f"📄 {f.zrodlo} (wynik RRF: {f.wynik})").classes(
                                        "font-bold text-slate-700"
                                    )
                                    ui.label(f.tresc).classes(
                                        "text-slate-600 whitespace-pre-line mt-1"
                                    )

                przycisk_wyslij.enable()

            pole_pytania.on("keydown.enter", wyslij_pytanie)
            przycisk_wyslij = ui.button("Zapytaj", on_click=wyslij_pytanie, icon="send")

    ui.timer(0.1, lambda: przeladuj_recznie(False), once=True)


ui.run(title="Lokalny Asystent Zarządzeń", port=8080, reload=False)
