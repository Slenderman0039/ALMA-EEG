"""Testi per l'utente (IT/EN). Unica fonte per referto, PDF e messaggi del server."""
from __future__ import annotations

DISCLAIMER = {
    "it": ("Strumento di ricerca. Non è un dispositivo medico e non fornisce diagnosi. I risultati sono stime automatiche "
           "che possono essere errate e devono essere valutate da un medico neurologo o neurofisiologo."),
    "en": ("Research tool. It is not a medical device and does not provide a diagnosis. Results are automated estimates "
           "that may be wrong and must be reviewed by a neurologist or clinical neurophysiologist."),
}

TOOL = {
    "ied": {"it": "Anomalie epilettiformi (punte/onde aguzze)", "en": "Epileptiform discharges (spikes/sharp waves)"},
    "loc": {"it": "Sede delle anomalie", "en": "Location of discharges"},
    "sz": {"it": "Crisi epilettica in corso", "en": "Ongoing seizure"},
    "abn": {"it": "Tracciato normale o patologico", "en": "Normal or abnormal recording"},
    "iiic": {"it": "Pattern di terapia intensiva (IIIC)", "en": "Critical-care patterns (IIIC)"},
}

VERDICT = {
    "ied": {"positive": {"it": "presenti", "en": "present"}, "uncertain": {"it": "dubbie", "en": "uncertain"},
            "negative": {"it": "non rilevate", "en": "not detected"}},
    "sz": {"positive": {"it": "probabile crisi", "en": "seizure likely"}, "uncertain": {"it": "dubbio", "en": "uncertain"},
           "negative": {"it": "non rilevata", "en": "not detected"}},
    "abn": {"positive": {"it": "probabilmente patologico", "en": "likely abnormal"}, "uncertain": {"it": "non determinabile", "en": "undetermined"},
            "negative": {"it": "probabilmente normale", "en": "likely normal"}},
}

LOC = {"frontal": {"it": "frontale", "en": "frontal"}, "temporal": {"it": "temporale", "en": "temporal"},
       "centro_parietal": {"it": "centro-parietale", "en": "centro-parietal"}, "occipital": {"it": "occipitale", "en": "occipital"},
       "generalized": {"it": "generalizzata", "en": "generalized"}}
IIIC = {"seizure": {"it": "crisi", "en": "seizure"}, "lpd": {"it": "LPD (scariche periodiche lateralizzate)", "en": "LPD"},
        "gpd": {"it": "GPD (scariche periodiche generalizzate)", "en": "GPD"}, "lrda": {"it": "LRDA (delta ritmica lateralizzata)", "en": "LRDA"},
        "grda": {"it": "GRDA (delta ritmica generalizzata)", "en": "GRDA"}, "other": {"it": "altro / nessun pattern specifico", "en": "other / no specific pattern"}}

LEVEL = {
    "green": {"it": "Nessuna anomalia rilevata dagli strumenti selezionati", "en": "No abnormality detected by the selected tools"},
    "yellow": {"it": "Risultato incerto: serve la valutazione di un medico", "en": "Uncertain result: a physician should review it"},
    "red": {"it": "Possibili anomalie rilevate: fai valutare il tracciato da un neurologo", "en": "Possible abnormalities detected: have a neurologist review the recording"},
}

NEXT = {
    "green": {"it": "Un esito verde non esclude una patologia: l'EEG può essere normale tra una crisi e l'altra. Se hai sintomi, parlane con il medico.",
              "en": "A green result does not rule out disease: EEG can be normal between seizures. If you have symptoms, talk to your doctor."},
    "yellow": {"it": "Il modello non è sicuro. Mostra il tracciato e questo referto al tuo neurologo.",
               "en": "The model is not confident. Show the recording and this report to your neurologist."},
    "red": {"it": "Non è una diagnosi. Prenota una valutazione con un neurologo e porta il tracciato originale. In caso di crisi in corso o malessere acuto chiama il 112/118.",
            "en": "This is not a diagnosis. Book a neurologist review and bring the original recording. If a seizure is ongoing or you feel acutely unwell, call emergency services."},
}

EXPERIMENTAL = {"it": "sperimentale: affidabilità limitata", "en": "experimental: limited reliability"}

LABELS = {
    "report": {"it": "Referto automatico ALMA-EEG", "en": "ALMA-EEG automated report"},
    "input": {"it": "Esame analizzato", "en": "Analyzed input"},
    "findings": {"it": "Reperti", "en": "Findings"},
    "conclusion": {"it": "Conclusione", "en": "Conclusion"},
    "method": {"it": "Metodo e affidabilità", "en": "Method and reliability"},
    "trace": {"it": "Tracciabilità", "en": "Traceability"},
    "model": {"it": "Modello", "en": "Model"},
    "date": {"it": "Data", "en": "Date"},
    "thresholds": {"it": "Soglie", "en": "Thresholds"},
    "image": {"it": "Immagine/foto", "en": "Image/photo"},
    "edf": {"it": "Segnale EEG (EDF)", "en": "EEG signal (EDF)"},
    "duration": {"it": "Durata", "en": "Duration"},
    "windows": {"it": "tratti analizzati", "en": "segments analyzed"},
    "events": {"it": "episodi", "en": "episodes"},
    "per_min": {"it": "al minuto", "en": "per minute"},
    "prob": {"it": "probabilità massima", "en": "maximum probability"},
    "mean_prob": {"it": "probabilità media", "en": "mean probability"},
    "prevalent": {"it": "prevalente", "en": "predominant"},
    "not_eval": {"it": "non valutata (nessuna anomalia epilettiforme)", "en": "not assessed (no epileptiform discharge)"},
    "fused": {"it": "modello visivo + rilevatore sul segnale", "en": "vision model + signal detector"},
    "vision": {"it": "modello visivo", "en": "vision model"},
    "seconds": {"it": "s", "en": "s"},
}

ERRORS = {
    "not_eeg": {"it": "L'immagine non sembra un tracciato EEG. Carica una foto o un'immagine con le tracce del tracciato ben visibili.",
                "en": "The image does not look like an EEG trace. Upload a photo or image where the trace channels are clearly visible."},
    "rotated": {"it": "Le tracce dell'immagine sono verticali: ruotala con i pulsanti Ruota finché le tracce sono orizzontali, con le etichette dei canali a sinistra.",
                "en": "The image traces are vertical: rotate it with the Rotate buttons until traces are horizontal, with channel labels on the left."},
    "too_large": {"it": "Il file è troppo grande.", "en": "The file is too large."},
    "busy": {"it": "Un'analisi è già in corso.", "en": "An analysis is already running."},
    "model": {"it": "Il modello non è ancora pronto.", "en": "The model is not ready yet."},
    "internal": {"it": "Si è verificato un errore imprevisto durante l'analisi.", "en": "An unexpected error occurred during the analysis."},
    "cancelled": {"it": "Analisi annullata.", "en": "Analysis cancelled."},
}


def t(table: dict, key: str, lang: str) -> str:
    return table[key]["it" if lang == "it" else "en"]


def num(x: float, lang: str, nd: int = 2) -> str:
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if lang == "it" else s


def pct(x: float, lang: str) -> str:
    return f"{num(100 * x, lang, 0)}%"
