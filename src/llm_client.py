from openai import OpenAI
from src.models import FragmentDokumentu

class LocalLLM:
    def __init__(
        self,
        base_url: str = "http://localhost:1234/v1",  # Domyślnie Ollama (dla LM Studio: http://localhost:1234/v1)
        api_key: str = "sk-lm-LSxHkjnv:0SpJM1T0foC0bJxyypfu",               # Wymagane przez bibliotekę, ignorowane lokalnie
        model: str = "bielik-11B-v3.0-Instruct.Q4_K_M"                         # Wpisz nazwę modelu, który masz pobrany lokalnie
    ):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model

    def odpowiedz(self, pytanie: str, kontekst: list[FragmentDokumentu]) -> str:
        if not kontekst:
            return "Nie znalazłem żadnych pasujących informacji w dokumentach."

        sformatowany_kontekst = "\n\n".join(
            [f"[Źródło: {f.zrodlo}]\n{f.tresc}" for f in kontekst]
        )

        prompt_systemowy = (
            "Jesteś precyzyjnym asystentem analizującym dokumenty w języku polskim. "
            "Odpowiadaj WYŁĄCZNIE na podstawie dostarczonego kontekstu. "
            "Jeśli w kontekście nie ma odpowiedzi, powiedz wprost, że nie masz tej informacji w dokumentach. "
            "Zawsze podawaj nazwę pliku źródłowego w nawiasie."
            "Nie zwracaj zródeł nie związanych z tematem."
        )

        prompt_uzytkownika = (
            f"KONTEKST Z DOKUMENTÓW:\n{sformatowany_kontekst}\n\n"
            f"PYTANIE UŻYTKOWNIKA: {pytanie}"
        )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": prompt_systemowy},
                {"role": "user", "content": prompt_uzytkownika},
            ],
            temperature=0.1,  # Niska temperatura = brak halucynacji, trzymanie się faktów
        )

        return response.choices[0].message.content or ""
