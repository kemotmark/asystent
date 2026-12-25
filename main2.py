import os
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from src.llm_client import LocalLLM
from src.loader import DocxLoader
from src.retriver import HybridRetriever


FOLDER_DOKUMENTOW = Path(__file__).resolve().parent / "dokumenty"
SCIEZKA_INDEKSU = Path(__file__).resolve().parent / "indeks_bazy.pkl"
FOLDER_DOKUMENTOW.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
PRESENCE_TIMEOUT_SECONDS = 45
presence_lock = threading.Lock()
presence_sessions: dict[str, float] = {}
queue_lock = threading.Lock()
query_queue: deque[str] = deque()
query_jobs: dict[str, dict] = {}
queue_worker_running = False


def wykonaj_zapytanie(pytanie: str, waga: float) -> dict:
    kandydaci = retriever.szukaj(pytanie, 8, waga)
    fragmenty = [
        fragment
        for fragment in kandydaci
        if jest_fragmentem_relewantnym(pytanie, fragment.tresc)
    ][:4]
    odpowiedz = llm.odpowiedz(pytanie, fragmenty)
    return {
        "odpowiedz": odpowiedz,
        "fragmenty": [
            {
                "zrodlo": fragment.zrodlo,
                "tresc": fragment.tresc,
                "wynik": fragment.wynik,
            }
            for fragment in fragmenty
        ],
    }


def przetworz_kolejke() -> None:
    global queue_worker_running
    while True:
        with queue_lock:
            if not query_queue:
                queue_worker_running = False
                return
            job_id = query_queue.popleft()
            job = query_jobs[job_id]
            job["status"] = "processing"

        try:
            wynik = wykonaj_zapytanie(job["pytanie"], job["waga"])
            status = "done"
            blad = None
        except Exception as exc:
            wynik = None
            status = "error"
            blad = str(exc)

        with queue_lock:
            job = query_jobs[job_id]
            job["status"] = status
            job["wynik"] = wynik
            job["blad"] = blad


def uruchom_przetwarzanie_kolejki() -> None:
    global queue_worker_running
    with queue_lock:
        if queue_worker_running:
            return
        queue_worker_running = True
    threading.Thread(target=przetworz_kolejke, daemon=True).start()


@app.after_request
def disable_page_cache(response):
    if request.path == "/" or request.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


def presence_id() -> str:
    identyfikator = request.cookies.get("presence_id")
    if identyfikator:
        return identyfikator
    return uuid.uuid4().hex


def cleanup_presence(now: float | None = None) -> None:
    teraz = time.monotonic() if now is None else now
    with presence_lock:
        wygasle = [
            identyfikator
            for identyfikator, ostatnia_aktywnosc in presence_sessions.items()
            if teraz - ostatnia_aktywnosc > PRESENCE_TIMEOUT_SECONDS
        ]
        for identyfikator in wygasle:
            presence_sessions.pop(identyfikator, None)


loader = DocxLoader(max_znakow=1000, zakladka=150)
retriever = HybridRetriever(sciezka_indeksu=str(SCIEZKA_INDEKSU))
llm = LocalLLM(
    base_url=os.getenv("LLM_BASE_URL", "http://localhost:1234/v1"),
    api_key=os.getenv("LLM_API_KEY", ""),
    model=os.getenv("LLM_MODEL", "qwen3-8b") #"qwen2.5-3b-instruct"),
)


def odswiez_indeks(wymus: bool = False) -> tuple[int, str]:
    aktualny_hash = retriever.oblicz_hash_folderu(str(FOLDER_DOKUMENTOW))
    if not wymus and retriever.wczytaj_z_dysku(aktualny_hash):
        return len(retriever.fragmenty), "wczytano z dysku"

    fragmenty = loader.wczytaj_folder(str(FOLDER_DOKUMENTOW))
    retriever.indeksuj(fragmenty, hash_folderu=aktualny_hash)
    return len(fragmenty), "przeliczono na nowo"


def jest_fragmentem_relewantnym(pytanie: str, fragment_tresc: str) -> bool:
    """Zabezpiecza ĹşrĂłdĹ‚a przed pokazaniem przypadkowo dopasowanych fragmentĂłw."""
    if retriever.wektory is None:
        return False

    identyczny_indeks = next(
        (
            index
            for index, fragment in enumerate(retriever.fragmenty)
            if fragment.tresc == fragment_tresc
        ),
        None,
    )
    if identyczny_indeks is None:
        return False

    wektor_pytania = retriever.model.encode([pytanie], normalize_embeddings=True)[0]
    podobienstwo_sematyczne = float(np.dot(retriever.wektory[identyczny_indeks], wektor_pytania))

    stopwords = {
        "a", "aby", "ale", "czy", "do", "dla", "i", "jak", "jest", "na", "o",
        "oraz", "po", "pod", "przy", "siÄ™", "to", "w", "we", "z", "ĹĽe",
    }

    def slowa(tekst: str) -> set[str]:
        return {
            slowo
            for slowo in re.findall(r"\w+", tekst.lower(), flags=re.UNICODE)
            if len(slowo) >= 3 and slowo not in stopwords
        }

    slowa_pytania = slowa(pytanie)
    slowa_fragmentu = slowa(fragment_tresc)
    wspolne_slowa = slowa_pytania & slowa_fragmentu
    pokrycie = len(wspolne_slowa) / len(slowa_pytania) if slowa_pytania else 0.0

    tokeny_pytania = retriever._tokenizuj(pytanie)
    wynik_bm25 = 0.0
    if retriever.bm25 is not None:
        wynik_bm25 = float(retriever.bm25.get_scores(tokeny_pytania)[identyczny_indeks])

    return podobienstwo_sematyczne >= 0.45 or (
        wynik_bm25 > 0 and pokrycie >= 0.35
    )


@app.get("/")
def strona_glowna():
    liczba, tryb = odswiez_indeks(wymus=False)
    odpowiedz = app.make_response(
        render_template("main2.html", liczba_fragmentow=liczba, tryb_indeksu=tryb)
    )
    odpowiedz.set_cookie(
        "presence_id",
        presence_id(),
        httponly=True,
        samesite="Lax",
        max_age=60 * 60 * 24 * 365,
    )
    return odpowiedz


@app.post("/api/presence/heartbeat")
def presence_heartbeat():
    cleanup_presence()
    identyfikator = presence_id()
    with presence_lock:
        presence_sessions[identyfikator] = time.monotonic()
        liczba_online = len(presence_sessions)
    return jsonify(online=liczba_online)


@app.get("/api/presence")
def presence_status():
    cleanup_presence()
    with presence_lock:
        liczba_online = len(presence_sessions)
    return jsonify(online=liczba_online)


@app.post("/api/upload")
def upload():
    zapisane = []
    for plik in request.files.getlist("pliki"):
        if not plik.filename:
            continue
        nazwa = secure_filename(plik.filename)
        if not nazwa.lower().endswith((".doc", ".docx", ".pdf")):
            continue
        plik.save(FOLDER_DOKUMENTOW / nazwa)
        zapisane.append(nazwa)

    if zapisane:
        liczba, tryb = odswiez_indeks(wymus=True)
        return jsonify(zapisane=zapisane, liczba_fragmentow=liczba, tryb_indeksu=tryb)
    return jsonify(zapisane=[], blad="Nie przesĹ‚ano ĹĽadnych plikĂłw DOC, DOCX lub PDF"), 400


@app.post("/api/reindex")
def reindex():
    liczba, tryb = odswiez_indeks(wymus=True)
    return jsonify(liczba_fragmentow=liczba, tryb_indeksu=tryb)


@app.post("/api/queue/join")
def queue_join():
    dane = request.get_json(silent=True) or {}
    pytanie = str(dane.get("pytanie", "")).strip()
    if not pytanie:
        return jsonify(blad="Wpisz pytanie."), 400

    try:
        waga = float(dane.get("waga_semantyczna", 0.6))
    except (TypeError, ValueError):
        waga = 0.6
    waga = min(1.0, max(0.0, waga))
    job_id = uuid.uuid4().hex

    with queue_lock:
        query_jobs[job_id] = {
            "pytanie": pytanie,
            "waga": waga,
            "status": "waiting",
            "wynik": None,
            "blad": None,
        }
        query_queue.append(job_id)
        pozycja = len(query_queue)
    uruchom_przetwarzanie_kolejki()
    return jsonify(job_id=job_id, pozycja=pozycja)


@app.get("/api/queue/status/<job_id>")
def queue_status(job_id: str):
    with queue_lock:
        job = query_jobs.get(job_id)
        if not job:
            return jsonify(blad="Nie znaleziono zapytania w kolejce."), 404

        status = job["status"]
        if status == "waiting":
            try:
                kolejka_index = list(query_queue).index(job_id)
                pozycja = kolejka_index + 2
                if kolejka_index == 0:
                    pozycja = 1
            except ValueError:
                pozycja = 1
        else:
            pozycja = 1 if status == "processing" else 0

        response = {
            "status": status,
            "pozycja": pozycja,
            "wynik": job.get("wynik"),
            "blad": job.get("blad"),
        }
    return jsonify(response)


@app.post("/api/search")
def search():
    dane = request.get_json(silent=True) or {}
    pytanie = str(dane.get("pytanie", "")).strip()
    if not pytanie:
        return jsonify(blad="Wpisz pytanie."), 400

    try:
        waga = float(dane.get("waga_semantyczna", 0.6))
    except (TypeError, ValueError):
        waga = 0.6
    waga = min(1.0, max(0.0, waga))

    return jsonify(wykonaj_zapytanie(pytanie, waga))


@app.get("/api/document")
def dokument():
    nazwa = request.args.get("nazwa", "")
    if not nazwa:
        return jsonify(blad="Nie podano nazwy dokumentu."), 400
    if nazwa.startswith("/") or "\\" in nazwa or ".." in Path(nazwa).parts:
        return jsonify(blad="NieprawidĹ‚owa nazwa dokumentu."), 400

    sciezka = FOLDER_DOKUMENTOW / nazwa
    try:
        sciezka.resolve().relative_to(FOLDER_DOKUMENTOW.resolve())
    except ValueError:
        return jsonify(blad="NieprawidĹ‚owa nazwa dokumentu."), 400
    if not sciezka.is_file():
        return jsonify(blad="Nie znaleziono dokumentu."), 404

    return jsonify(nazwa=nazwa, tresc=loader.wczytaj_caly_tekst(str(sciezka)))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8080, debug=False)
