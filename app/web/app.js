/* ALMA-EEG — interfaccia (vanilla JS, nessuna dipendenza esterna). */
"use strict";

const STR = {
  it: {
    idleLabel: "Libera la GPU dopo", idleNever: "Mai", idleHelp: "Quando non analizzi nulla, il modello lascia la memoria della scheda video. Alla prossima analisi si ricarica da solo (circa 20 secondi).",
    standby: "In attesa · GPU libera", reloadingModel: "Ricarico il modello sulla GPU…",
    summaryEyebrow: "Valutazione di ALMA-EEG", v_info: "Indicazione",
    durLabel: "Per immagini e foto, secondi mostrati:", backToUpload: "Torna al caricamento",
    homeTitle: "Analizza un tracciato EEG", homeLead: "Carica un file EDF, un PDF, un'immagine o la foto dello schermo: ALMA-EEG esegue sempre l'analisi completa e prepara il referto.",
    privacyShort: "Tutto resta su questo computer: nessun file viene inviato in rete.", adjustTitle: "Controlla e avvia",
    adjustLead: "Sistema l'immagine se serve, poi avvia l'analisi completa.",
    navLabel: "Navigazione", navNew: "Nuova analisi", navResults: "Risultati", navSettings: "Impostazioni", navCredits: "Crediti",
    disclaimerShort: "Strumento di ricerca · non è un dispositivo medico", startError: "Avvio non riuscito",
    modeHelp: "Professionale: tracciato, probabilità per strumento e referto modificabile. Semplice: semaforo e spiegazioni in parole semplici.",
    langLabel: "Lingua", themeLabel: "Tema", themeLight: "Chiaro", themeDark: "Scuro", engineTitle: "Motore",
    author: "Autore", idea: "Idea del modello", versionLabel: "Versione", licenseCode: "Licenza del codice", licenseWeights: "Licenza dei pesi",
    ncNote: "(uso non commerciale)", baseModel: "Modello base", trainData: "Dati di addestramento", evalData: "Dati di valutazione esterna",
    noData: "Nessun dato di pazienti è distribuito con l'app.", thirdParty: "Software e risorse di terze parti",
    st_start: "Avvio del motore", st_base: "Caricamento del modello (Qwen3-VL-4B)", st_adapter: "Adattatore ALMA-EEG",
    st_processor: "Preparazione delle immagini", st_signal: "Modelli sul segnale", st_done: "Pronto",
    stepUpload: "Carica il tracciato", stepTools: "Scegli cosa valutare",
    eDevice: "Dispositivo", ePrecision: "Precisione", eModel: "Modello", eThresholds: "Soglie", eLoad: "Caricamento",
    skip: "Vai al contenuto", modelLabel: "Modello", switching: "Cambio modello…", switched: "Modello attivo", busy: "Attendi la fine dell'analisi", brandSub: "Ricerca · non diagnostico", modeLabel: "Modalità", modePro: "Professionale", modeSimple: "Semplice",
    theme: "Tema chiaro/scuro", loadingModel: "Caricamento modello…", ready: "Modello pronto", modelError: "Modello non disponibile",
    demo: "Modalità dimostrativa (dati finti)",
    disclaimer: "Strumento di ricerca. Non è un dispositivo medico e non fornisce diagnosi: i risultati vanno valutati da un neurologo.",
    newTitle: "Nuova analisi", newLead: "Carica la foto o l'immagine di un tracciato, un PDF, un file EDF, oppure foto ed EDF insieme.",
    dropTitle: "Trascina qui i file", dropHint: "JPG, PNG, HEIC (iPhone), PDF oppure EDF/BDF · max 2 file (immagine + segnale)", browse: "Scegli file",
    imgPanel: "Immagine", cropHint: "Riquadra solo le tracce del tracciato, escludendo bordi e intestazioni.", cropReset: "Tutta l'immagine",
    secondsLabel: "Secondi mostrati nell'immagine", secondsHelp: "Di solito una pagina EEG mostra 10 secondi. Le punte si valutano su tratti di 4 s, le crisi su 10 s.",
    edfPanel: "Segnale EEG", useSignal: "Usa anche i modelli sul segnale: punte, crisi, normale/patologico, terapia intensiva (più accurati)",
    toolsTitle: "Cosa vuoi valutare?", analyze: "Avvia analisi", privacyTitle: "Privacy",
    privacyText: "Tutto avviene su questo computer. Nessun file viene inviato in rete o salvato: alla chiusura dell'app i dati vengono cancellati.",
    analyzing: "Analisi in corso", cancel: "Annulla", results: "Risultati", exportPdf: "Esporta PDF", newAnalysis: "Nuova analisi",
    viewer: "Tracciato", events: "Episodi", report: "Referto", copy: "Copia", copied: "Testo copiato",
    reportEdit: "Testo del referto (modificabile)", reportHelp: "Puoi modificare il testo: il PDF esportato userà la tua versione, con i dati del modello in coda.",
    full: "Report completo", fullDesc: "Tutti gli strumenti e il referto", single: "Oppure strumenti singoli",
    t_ied: "Punte epilettiformi", d_ied: "Cerca punte e onde aguzze (tratti da 4 s)",
    t_loc: "Sede delle punte", d_loc: "Frontale, temporale, centro-parietale, occipitale, generalizzata",
    t_sz: "Crisi in corso", d_sz: "Riconosce una crisi elettrografica (tratti da 10 s)",
    t_abn: "Normale o patologico", d_abn: "Giudizio globale sul tracciato",
    t_iiic: "Pattern di terapia intensiva", d_iiic: "Crisi, LPD, GPD, LRDA, GRDA",
    experimental: "sperimentale", reliable: "affidabile",
    needFile: "Carica un'immagine, un PDF o un file EDF.", needModel: "Attendi che il modello sia pronto.", needTool: "Seleziona almeno uno strumento.",
    ready2go: "Pronto per l'analisi.",
    q_small: "Risoluzione bassa", q_blur: "Immagine sfocata", q_exposure: "Troppo scura o senza contrasto", q_rotated: "Ruotata", q_ok: "Qualità buona",
    rotL: "Ruota a sinistra", rotR: "Ruota a destra", rotWarn: "Le tracce sembrano verticali: ruota l'immagine finché sono orizzontali, con le etichette dei canali a sinistra.",
    duration: "Durata", fs: "Campionamento", channels: "Canali nel file", file: "File", loaded: "Caricato",
    page: "Pagina", stage_queued: "In coda…", stage_eeg_check: "Verifica che sia un tracciato EEG", stage_ied: "Ricerca di punte epilettiformi",
    stage_ied_signal: "Rilevatore sul segnale", stage_loc: "Localizzazione delle anomalie", stage_sz: "Ricerca di crisi", stage_abn: "Valutazione globale",
    stage_iiic: "Pattern di terapia intensiva", stage_done: "Completato", remaining: "Tempo stimato rimanente", seconds_short: "s",
    banner_green: "Nessuna anomalia rilevata dagli strumenti selezionati", banner_yellow: "Risultato incerto: serve la valutazione di un medico",
    banner_red: "Possibili anomalie rilevate", v_positive: "Positivo", v_uncertain: "Incerto", v_negative: "Negativo",
    maxProb: "Probabilità massima", meanProb: "Probabilità media", threshold: "soglia", uncertainBand: "fascia incerta",
    measured: "Affidabilità misurata", sens: "Sensibilità", spec: "Specificità", bacc: "Accuratezza bilanciata",
    windows: "tratti", perMin: "/min", episodes: "episodi", start: "Inizio", end: "Fine", prob: "Prob.", kind: "Tipo",
    notEval: "Non valutata: nessuna punta nei tratti analizzati.", predominant: "Prevalente",
    loc_frontal: "Frontale", loc_temporal: "Temporale", loc_centro_parietal: "Centro-parietale", loc_occipital: "Occipitale", loc_generalized: "Generalizzata",
    iiic_seizure: "Crisi", iiic_lpd: "LPD", iiic_gpd: "GPD", iiic_lrda: "LRDA", iiic_grda: "GRDA", iiic_other: "Altro",
    legPos: "Positivo", legUnc: "Incerto", legNeg: "Negativo", nPos: "positivi", nUnc: "incerti", prev: "Indietro", next: "Avanti",
    fused: "Modello visivo + rilevatore sul segnale", vision: "Modello visivo",
    s_title_green: "Il controllo non ha trovato anomalie", s_title_yellow: "Il risultato non è chiaro", s_title_red: "Sono state trovate possibili anomalie",
    s_sub_green: "Negli aspetti che lo strumento sa valutare, il tracciato non mostra segni sospetti.",
    s_sub_yellow: "Lo strumento non è abbastanza sicuro per dare una risposta: serve l'occhio di un medico.",
    s_sub_red: "Alcuni tratti del tracciato hanno caratteristiche che meritano la valutazione di un neurologo.",
    s_what: "Cosa significa", s_next: "Cosa fare adesso", s_trust: "Quanto è affidabile?",
    s_next_green: "Un esito verde non esclude una malattia: l'EEG può essere normale tra una crisi e l'altra. Se hai sintomi, parlane con il tuo medico.",
    s_next_yellow: "Mostra il tracciato e il referto PDF al tuo neurologo: potrà valutarlo con l'esame completo.",
    s_next_red: "Non è una diagnosi. Prenota una visita neurologica e porta il tracciato originale. Se una crisi è in corso o stai male, chiama il 112/118.",
    s_ied_pos: "Sono state viste onde con l'aspetto tipico delle \"punte\" epilettiformi.", s_ied_unc: "Ci sono alcune onde dubbie che potrebbero essere punte.",
    s_ied_neg: "Non sono state viste punte epilettiformi.", s_sz_pos: "Un tratto ha l'aspetto di una crisi epilettica in corso.",
    s_sz_unc: "Un tratto potrebbe somigliare a una crisi, ma lo strumento non è sicuro.", s_sz_neg: "Non ci sono segni di una crisi in corso.",
    s_abn_pos: "Il tracciato nel suo insieme potrebbe non essere normale (valutazione sperimentale).",
    s_abn_neg: "Il tracciato nel suo insieme sembra normale (valutazione sperimentale).", s_abn_unc: "Non è possibile dire se il tracciato sia normale (valutazione sperimentale).",
    s_trust_sens: "tracciati con punte riconosciuti, su 100", s_trust_spec: "tracciati senza punte segnalati per errore, su 100",
    s_trust_note: "Numeri misurati su 84 pazienti mai visti dal modello. Le foto reali possono rendere meno delle immagini di prova.",
    downloadPdf: "Scarica il referto PDF", tech: "Dettagli tecnici",
    errTitle: "Impossibile completare l'analisi", forceRun: "Analizza comunque", saved: "PDF salvato", pdfErr: "Esportazione non riuscita",
    inputSignal: "Segnale EDF", inputImage: "Immagine",
  },
  en: {
    idleLabel: "Free the GPU after", idleNever: "Never", idleHelp: "When you are not analyzing, the model leaves the graphics card memory. It reloads by itself at the next analysis (about 20 seconds).",
    standby: "Idle · GPU free", reloadingModel: "Reloading the model on the GPU…",
    summaryEyebrow: "ALMA-EEG assessment", v_info: "Indication",
    durLabel: "For images and photos, seconds shown:", backToUpload: "Back to upload",
    homeTitle: "Analyze an EEG trace", homeLead: "Upload an EDF file, a PDF, an image or a photo of the screen: ALMA-EEG always runs the full analysis and drafts the report.",
    privacyShort: "Everything stays on this computer: no file is sent over the network.", adjustTitle: "Check and start",
    adjustLead: "Adjust the image if needed, then start the full analysis.",
    navLabel: "Navigation", navNew: "New analysis", navResults: "Results", navSettings: "Settings", navCredits: "Credits",
    disclaimerShort: "Research tool · not a medical device", startError: "Startup failed",
    modeHelp: "Professional: trace, per-tool probabilities and editable report. Simple: traffic light and plain-language explanations.",
    langLabel: "Language", themeLabel: "Theme", themeLight: "Light", themeDark: "Dark", engineTitle: "Engine",
    author: "Author", idea: "Model idea", versionLabel: "Version", licenseCode: "Code license", licenseWeights: "Weights license",
    ncNote: "(non-commercial)", baseModel: "Base model", trainData: "Training data", evalData: "External evaluation data",
    noData: "No patient data is distributed with the app.", thirdParty: "Third-party software and assets",
    st_start: "Starting the engine", st_base: "Loading the model (Qwen3-VL-4B)", st_adapter: "ALMA-EEG adapter",
    st_processor: "Preparing image processing", st_signal: "Signal models", st_done: "Ready",
    stepUpload: "Upload the trace", stepTools: "Choose what to assess",
    eDevice: "Device", ePrecision: "Precision", eModel: "Model", eThresholds: "Thresholds", eLoad: "Load time",
    skip: "Skip to content", modelLabel: "Model", switching: "Switching model…", switched: "Active model", busy: "Wait for the analysis to finish", brandSub: "Research · non-diagnostic", modeLabel: "Mode", modePro: "Professional", modeSimple: "Simple",
    theme: "Light/dark theme", loadingModel: "Loading model…", ready: "Model ready", modelError: "Model unavailable", demo: "Demo mode (fake data)",
    disclaimer: "Research tool. Not a medical device and not a diagnosis: results must be reviewed by a neurologist.",
    newTitle: "New analysis", newLead: "Upload a photo or image of an EEG trace, a PDF, an EDF file, or a photo and an EDF together.",
    dropTitle: "Drop files here", dropHint: "JPG, PNG, HEIC (iPhone), PDF or EDF/BDF · up to 2 files (image + signal)", browse: "Choose files",
    imgPanel: "Image", cropHint: "Frame only the trace channels, excluding borders and headers.", cropReset: "Whole image",
    secondsLabel: "Seconds shown in the image", secondsHelp: "An EEG page usually shows 10 seconds. Spikes are assessed on 4-s segments, seizures on 10 s.",
    edfPanel: "EEG signal", useSignal: "Also use the signal models: spikes, seizures, normal/abnormal, critical care (more accurate)",
    toolsTitle: "What do you want to assess?", analyze: "Start analysis", privacyTitle: "Privacy",
    privacyText: "Everything runs on this computer. No file is sent over the network or stored: data is deleted when the app closes.",
    analyzing: "Analysis in progress", cancel: "Cancel", results: "Results", exportPdf: "Export PDF", newAnalysis: "New analysis",
    viewer: "Trace", events: "Episodes", report: "Report", copy: "Copy", copied: "Text copied",
    reportEdit: "Report text (editable)", reportHelp: "You can edit the text: the exported PDF will use your version, with the model data appended.",
    full: "Full report", fullDesc: "All tools and the report", single: "Or single tools",
    t_ied: "Epileptiform spikes", d_ied: "Looks for spikes and sharp waves (4-s segments)",
    t_loc: "Spike location", d_loc: "Frontal, temporal, centro-parietal, occipital, generalized",
    t_sz: "Ongoing seizure", d_sz: "Recognizes an electrographic seizure (10-s segments)",
    t_abn: "Normal or abnormal", d_abn: "Global judgement of the recording",
    t_iiic: "Critical-care patterns", d_iiic: "Seizure, LPD, GPD, LRDA, GRDA",
    experimental: "experimental", reliable: "reliable",
    needFile: "Upload an image, a PDF or an EDF file.", needModel: "Wait for the model to be ready.", needTool: "Select at least one tool.",
    ready2go: "Ready to analyze.",
    q_small: "Low resolution", q_blur: "Blurry image", q_exposure: "Too dark or low contrast", q_rotated: "Rotated", q_ok: "Good quality",
    rotL: "Rotate left", rotR: "Rotate right", rotWarn: "Traces look vertical: rotate the image until they are horizontal, with channel labels on the left.",
    duration: "Duration", fs: "Sampling", channels: "Channels in file", file: "File", loaded: "Loaded",
    page: "Page", stage_queued: "Queued…", stage_eeg_check: "Checking it is an EEG trace", stage_ied: "Searching for epileptiform spikes",
    stage_ied_signal: "Signal detector", stage_loc: "Locating discharges", stage_sz: "Searching for seizures", stage_abn: "Global assessment",
    stage_iiic: "Critical-care patterns", stage_done: "Done", remaining: "Estimated time remaining", seconds_short: "s",
    banner_green: "No abnormality detected by the selected tools", banner_yellow: "Uncertain result: a physician should review it",
    banner_red: "Possible abnormalities detected", v_positive: "Positive", v_uncertain: "Uncertain", v_negative: "Negative",
    maxProb: "Maximum probability", meanProb: "Mean probability", threshold: "threshold", uncertainBand: "uncertain band",
    measured: "Measured reliability", sens: "Sensitivity", spec: "Specificity", bacc: "Balanced accuracy",
    windows: "segments", perMin: "/min", episodes: "episodes", start: "Start", end: "End", prob: "Prob.", kind: "Type",
    notEval: "Not assessed: no spikes in the analyzed segments.", predominant: "Predominant",
    loc_frontal: "Frontal", loc_temporal: "Temporal", loc_centro_parietal: "Centro-parietal", loc_occipital: "Occipital", loc_generalized: "Generalized",
    iiic_seizure: "Seizure", iiic_lpd: "LPD", iiic_gpd: "GPD", iiic_lrda: "LRDA", iiic_grda: "GRDA", iiic_other: "Other",
    legPos: "Positive", legUnc: "Uncertain", legNeg: "Negative", nPos: "positive", nUnc: "uncertain", prev: "Back", next: "Next",
    fused: "Vision model + signal detector", vision: "Vision model",
    s_title_green: "The check found no abnormalities", s_title_yellow: "The result is not clear", s_title_red: "Possible abnormalities were found",
    s_sub_green: "For what the tool can assess, the recording shows no suspicious signs.",
    s_sub_yellow: "The tool is not confident enough to answer: a physician should look at it.",
    s_sub_red: "Some parts of the recording have features that a neurologist should review.",
    s_what: "What it means", s_next: "What to do now", s_trust: "How reliable is it?",
    s_next_green: "A green result does not rule out disease: EEG can be normal between seizures. If you have symptoms, talk to your doctor.",
    s_next_yellow: "Show the recording and the PDF report to your neurologist, who can assess the full exam.",
    s_next_red: "This is not a diagnosis. Book a neurology visit and bring the original recording. If a seizure is ongoing or you feel unwell, call emergency services.",
    s_ied_pos: "Waves with the typical look of epileptiform \"spikes\" were seen.", s_ied_unc: "Some doubtful waves might be spikes.",
    s_ied_neg: "No epileptiform spikes were seen.", s_sz_pos: "One segment looks like an ongoing seizure.",
    s_sz_unc: "One segment might resemble a seizure, but the tool is not sure.", s_sz_neg: "There are no signs of an ongoing seizure.",
    s_abn_pos: "Overall the recording may not be normal (experimental assessment).",
    s_abn_neg: "Overall the recording looks normal (experimental assessment).", s_abn_unc: "It is not possible to say whether the recording is normal (experimental).",
    s_trust_sens: "recordings with spikes recognized, out of 100", s_trust_spec: "recordings without spikes flagged by mistake, out of 100",
    s_trust_note: "Measured on 84 patients never seen by the model. Real photos may perform worse than test images.",
    downloadPdf: "Download PDF report", tech: "Technical details",
    errTitle: "The analysis could not be completed", forceRun: "Analyze anyway", saved: "PDF saved", pdfErr: "Export failed",
    inputSignal: "EDF signal", inputImage: "Image",
  },
};

const TOOL_ICON = { ied: "zap", loc: "map-pin", sz: "waves", abn: "brain", iiic: "heart-pulse" };
const TOOLS = ["ied", "loc", "sz", "abn", "iiic"];
const SIG_KEY = { ied: "ied_fused", sz: "sz_fused", abn: "abn_rec", iiic: "iiic_sig", loc: "loc_fused" };
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c !== null && c !== undefined) e.append(c.nodeType ? c : document.createTextNode(String(c)));
  return e;
};
const icon = (name, cls = "ic") => { const s = document.createElementNS("http://www.w3.org/2000/svg", "svg"); s.setAttribute("class", cls); s.setAttribute("aria-hidden", "true");
  const u = document.createElementNS("http://www.w3.org/2000/svg", "use"); u.setAttribute("href", "#i-" + name); s.append(u); return s; };

const S = {
  token: new URLSearchParams(location.search).get("t") || "",
  lang: "it", mode: "pro", theme: "light", status: null,
  files: { image: null, edf: null }, inspect: { image: null, edf: null }, page: 0, crop: [0, 0, 1, 1], rotate: 0,
  tools: new Set(["full"]), jobs: [], results: [], active: 0, viewerTool: null, tracePos: 0,
};
const T = (k) => (STR[S.lang][k] ?? STR.it[k] ?? k);
const fmt = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d).replace(".", S.lang === "it" ? "," : "."));
const pct = (x) => (x == null ? "—" : Math.round(100 * x) + "%");
const mmss = (s) => { s = Math.round(s); return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0"); };

async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { "X-Token": S.token, ...(opts.headers || {}) } });
  const ct = r.headers.get("content-type") || "";
  if (ct.includes("application/json")) {
    const j = await r.json();
    if (!r.ok) throw j.error || { it: "Errore", en: "Error" };
    return j;
  }
  if (!r.ok) throw { it: "Errore di rete", en: "Network error" };
  return r;
}
function toast(msg, ms = 3200) { const t = $("#toast"); t.textContent = msg; t.hidden = false; clearTimeout(toast._h); toast._h = setTimeout(() => (t.hidden = true), ms); }
const errMsg = (e) => (e && (e[S.lang] || e.en || e.message)) || String(e);

/* ---------------- i18n / tema / modalità ---------------- */
function applyI18n() {
  document.documentElement.lang = S.lang;
  document.querySelectorAll("[data-i18n]").forEach((n) => (n.textContent = T(n.dataset.i18n)));
  document.querySelectorAll("[data-i18n-aria]").forEach((n) => n.setAttribute("aria-label", T(n.dataset.i18nAria)));
  document.querySelectorAll(".lang-btn").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.lang === S.lang)));
  renderStatus(); renderSplash(); renderEngineInfo(); renderTools(); updateAnalyze();
  if (S.models) { [...$("#model-select").options].forEach((o) => { const m = S.models.find((x) => x.id === o.value); if (m) o.textContent = m.label[S.lang]; }); markModel(); }
  if (!$("#view-results").hidden) renderResults();
}
function setMode(m) {
  S.mode = m; document.documentElement.dataset.mode = m; localStorage.setItem("alma.mode", m);
  document.querySelectorAll(".seg-btn").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.mode === m)));
  if (!$("#view-results").hidden) renderResults();
}
function setTheme(t) {
  S.theme = t; document.documentElement.dataset.theme = t; localStorage.setItem("alma.theme", t);
  document.querySelectorAll(".theme-btn").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.themeSet === t)));
  if (!$("#view-results").hidden) drawViewer();
}
const VIEWS = ["new", "results", "settings", "credits"];
function show(view) {
  for (const v of VIEWS) $("#view-" + v).hidden = v !== view;
  const navOf = view;
  document.querySelectorAll(".nav-btn").forEach((b) => { if (b.dataset.nav === navOf) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current"); });
  $('.nav-btn[data-nav="results"]').disabled = !S.results.some((r) => r.state === "done");
  $("#main").focus({ preventScroll: true }); window.scrollTo({ top: 0 });
}

/* ---------------- stato modello ---------------- */
function renderStatus() {
  const p = $("#status"), st = S.status;
  p.classList.remove("ready", "error");
  let txt = T("loadingModel");
  if (st && st.engine) {
    const e = st.engine;
    if (e.ready && e.standby) { p.classList.add("ready"); txt = T("standby"); }
    else if (e.ready) { p.classList.add("ready"); txt = e.device === "fake" ? T("demo") : `${T("ready")} · ${e.gpu || e.device} · ${e.precision}`; }
    else if (e.error) { p.classList.add("error"); txt = T("modelError"); p.title = e.error; }
  }
  p.querySelector(".status-text").textContent = txt;
}
const STAGE_KEYS = ["start", "base", "adapter", "processor", "signal"];
function renderSplash() {
  const sp = $("#splash"); if (!sp || sp.hidden) return;
  const e = (S.status && S.status.engine) || {};
  const stage = e.stage || "start", p = Math.round(100 * (e.progress || 0)), cur = STAGE_KEYS.indexOf(stage);
  $("#splash-steps").replaceChildren(...STAGE_KEYS.map((k, i) => {
    const st = stage === "done" || i < cur ? "done" : i === cur ? "active" : "";
    return el("li", { "data-state": st }, el("span", { class: "dotstep", "aria-hidden": "true" }), T("st_" + k));
  }));
  $("#splash-fill").style.width = p + "%"; $("#splash-bar").setAttribute("aria-valuenow", String(p));
  $("#splash-pct").textContent = p + "%"; $("#splash-stage").textContent = T("st_" + (STAGE_KEYS.includes(stage) ? stage : "done"));
  if (e.error) { $("#splash-error").hidden = false; $("#splash-error-text").textContent = e.error; sp.classList.add("failed"); }
}
function platformReady() { const e = S.status && S.status.engine; return !!(e && (e.platform_ready || (e.ready && e.platform_ready === undefined))); }
function closeSplash() {
  const sp = $("#splash"); if (!sp || sp.hidden) return;
  sp.classList.add("leaving"); setTimeout(() => { sp.hidden = true; $("#main").focus({ preventScroll: true }); }, 380);
}
function renderEngineInfo() {
  const e = S.status && S.status.engine, box = $("#engine-info"); if (!box) return;
  if (!e) { box.replaceChildren(); return; }
  const rows = [["eModel", "ALMA-EEG"], ["eDevice", e.gpu ? `${e.gpu}` : e.device], ["ePrecision", e.precision], ["eThresholds", S.status.thresholds], ["eLoad", e.load_s != null ? `${e.load_s} s` : "—"]];
  box.replaceChildren(...rows.flatMap(([k, v]) => [el("dt", {}, T(k)), el("dd", {}, String(v ?? "—"))]));
  const cv = $("#cred-version"); if (cv && S.status.version) cv.textContent = S.status.version;
}
async function loadModels() {
  try {
    const r = await api("/api/models"); S.models = r.models;
    const sel = $("#model-select"); sel.innerHTML = "";
    for (const m of r.models) sel.append(el("option", { value: m.id, title: m.note[S.lang] }, m.label[S.lang]));
    sel.value = r.active || ""; $("#model-pick").hidden = r.models.length < 2; markModel();
  } catch (e) { /* nessun registro */ }
}
function markModel() {
  const m = (S.models || []).find((x) => x.id === $("#model-select").value);
  $("#model-exp").hidden = !(m && m.status !== "stable");
  $("#model-pick").title = m ? `${m.label[S.lang]} — ${m.note[S.lang]}` : "";
}
async function switchModel(id) {
  const sel = $("#model-select"), prev = S.status && S.status.model && S.status.model.id;
  sel.disabled = true; $("#status .status-text").textContent = T("switching");
  try {
    const fd = new FormData(); fd.append("id", id);
    await api("/api/model", { method: "POST", body: fd });
    S.status = await api("/api/status"); renderStatus(); renderTools(); updateAnalyze(); markModel();
    toast(`${T("switched")}: ${sel.selectedOptions[0].textContent}`);
  } catch (e) { toast(errMsg(e), 4000); if (prev) sel.value = prev; renderStatus(); }
  sel.disabled = false;
}
async function pollStatus() {
  try { S.status = await api("/api/status"); renderStatus(); renderSplash(); renderEngineInfo(); renderTools(); updateAnalyze(); } catch (e) { /* riprova */ }
  const e = S.status && S.status.engine;
  if (e && e.error) return;                       // errore: resta sulla schermata di avvio con il messaggio
  if (!platformReady()) { setTimeout(pollStatus, 400); return; }
  if (!S.models) loadModels();
  setTimeout(closeSplash, 350);                   // la barra mostra il 100% prima di aprire l'app
  if (!pollStatus.idle) { pollStatus.idle = setInterval(async () => { try { S.status = await api("/api/status"); renderStatus(); renderEngineInfo(); } catch (e) {} }, 20000); }
}

/* ---------------- strumenti ---------------- */
function reliabilityBadge(t) {
  const exp = S.status && S.status.experimental && S.status.experimental.includes(t);
  if (exp) return el("span", { class: "badge badge-exp" }, T("experimental"));
  const rel = S.status && S.status.reliability, sk = SIG_KEY[t];  // EDF + segnale: numeri del modello effettivamente usato
  const r = rel && rel[S.files.edf && $("#use-signal").checked && rel[sk] ? sk : t];
  if (!r) return null;
  if (r.auroc != null) return el("span", { class: "badge badge-ok" }, `AUROC ${fmt(r.auroc)}`);
  return el("span", { class: "badge badge-neutral" }, `BA ${fmt(r.balanced_accuracy)}`);
}
function renderTools() {
  const box = $("#tool-list"); box.innerHTML = "";
  const full = S.tools.has("full");
  box.append(el("button", { class: "tool full", type: "button", "aria-pressed": String(full), onclick: () => { S.tools = new Set(["full"]); renderTools(); updateAnalyze(); } },
    el("span", { class: "tic" }, icon("file-heart")), el("span", {}, el("span", { class: "tname" }, T("full")), el("span", { class: "tdesc" }, T("fullDesc"))),
    el("span", { class: "badge badge-ok" }, icon("circle-check"))));
  box.append(el("div", { class: "tool-sep" }, T("single")));
  for (const t of TOOLS) {
    const on = !full && S.tools.has(t);
    box.append(el("button", { class: "tool", type: "button", "aria-pressed": String(on), onclick: () => {
      S.tools.delete("full"); S.tools.has(t) ? S.tools.delete(t) : S.tools.add(t); renderTools(); updateAnalyze(); } },
      el("span", { class: "tic" }, icon(TOOL_ICON[t])), el("span", {}, el("span", { class: "tname" }, T("t_" + t)), el("span", { class: "tdesc" }, T("d_" + t))),
      reliabilityBadge(t)));
  }
}
function updateAnalyze() {
  const ready = S.status && S.status.engine && S.status.engine.ready;
  const hasFile = !!(S.inspect.image || S.inspect.edf);
  const hasTool = S.tools.size > 0;
  $("#btn-analyze").disabled = !(ready && hasFile && hasTool);
  $("#analyze-hint").textContent = !hasFile ? T("needFile") : !ready ? T("needModel") : !hasTool ? T("needTool") : T("ready2go");
}

/* ---------------- file ---------------- */
const isSignal = (n) => /\.(edf|bdf)$/i.test(n);
async function addFiles(list) {
  for (const f of list) {
    const slot = isSignal(f.name) ? "edf" : "image";
    S.files[slot] = f; S.inspect[slot] = null;
    renderChips();
    const fd = new FormData(); fd.append("file", f);
    try {
      const r = await api("/api/inspect", { method: "POST", body: fd });
      S.inspect[slot] = r;
      if (slot === "image") { S.page = 0; S.crop = [0, 0, 1, 1]; S.rotate = 0; renderImagePanel(); } else renderEdfPanel();
    } catch (e) { S.files[slot] = null; toast(errMsg(e), 5000); }
    renderChips(); renderTools(); updateAnalyze();
  }
  autoStart();
}
function resetNew() {
  document.body.classList.remove("focus");
  S.files = { image: null, edf: null }; S.inspect = { image: null, edf: null }; S.crop = [0, 0, 1, 1]; S.rotate = 0; S.page = 0;
  $("#adjust").hidden = true; $("#img-panel").hidden = true; $("#edf-panel").hidden = true; renderChips(); updateAnalyze();
}
function needsAdjust() {
  const r = S.inspect.image; if (!r) return false;
  const q = r.quality && r.quality[S.page];
  return !!((q && q.warnings.includes("rotated")) || (r.pages && r.pages > 1));
}
function autoStart() {
  if (!(S.inspect.image || S.inspect.edf)) return;
  if (needsAdjust()) { $("#adjust").hidden = false; $("#adjust").scrollIntoView({ behavior: "smooth", block: "start" }); return; }
  const go = () => (platformReady() ? startAnalysis(false) : setTimeout(go, 500));
  setTimeout(go, 600);   // breve attesa: se l'utente trascina immagine + EDF insieme, partono nella stessa analisi
}
function renderChips() {
  const ul = $("#file-chips"); ul.innerHTML = "";
  for (const slot of ["image", "edf"]) {
    const f = S.files[slot]; if (!f) continue;
    ul.append(el("li", { class: "chip" }, icon(slot === "edf" ? "activity" : f.name.toLowerCase().endsWith(".pdf") ? "file-text" : "image"),
      el("span", { class: "name", title: f.name }, f.name),
      S.inspect[slot] ? null : icon("loader-circle"),
      el("button", { type: "button", "aria-label": "Rimuovi " + f.name, onclick: () => { S.files[slot] = null; S.inspect[slot] = null;
        $(slot === "edf" ? "#edf-panel" : "#img-panel").hidden = true; renderChips(); renderTools(); updateAnalyze(); } }, icon("x"))));
  }
}
function renderImagePanel() {
  const r = S.inspect.image; $("#img-panel").hidden = false;
  const pages = $("#pdf-pages"); pages.innerHTML = ""; pages.hidden = r.pages < 2;
  for (let i = 0; i < r.pages; i++) pages.append(el("button", { class: "btn btn-sm " + (i === S.page ? "btn-primary" : "btn-secondary"), type: "button",
    onclick: () => { S.page = i; S.crop = [0, 0, 1, 1]; S.rotate = 0; renderImagePanel(); } }, `${T("page")} ${i + 1}`));
  const src = "data:image/png;base64," + r.previews[S.page];
  rotatedPreview(src, S.rotate).then((u) => { $("#img-preview").src = u; placeCrop(); });
  const q = r.quality[S.page], qb = $("#quality"); qb.innerHTML = "";
  const vertical = q.warnings.includes("rotated") !== (S.rotate % 180 === 90);   // 90/270 gradi scambiano verticale/orizzontale
  const warns = q.warnings.filter((w) => w !== "rotated").concat(vertical ? ["rotated"] : []);
  if (!warns.length) qb.append(el("span", { class: "badge badge-ok" }, icon("circle-check"), T("q_ok")));
  for (const w of warns) qb.append(el("span", { class: "badge badge-warn" }, icon("triangle-alert"), T("q_" + w)));
  qb.append(el("span", { class: "badge badge-neutral" }, `${q.width}×${q.height}`));
  $("#rot-warn").hidden = !vertical;
}
function rotatedPreview(src, deg) {
  if (!deg) return Promise.resolve(src);
  return new Promise((res) => { const im = new Image(); im.onload = () => {
    const c = document.createElement("canvas"), sw = deg % 180 === 90; c.width = sw ? im.height : im.width; c.height = sw ? im.width : im.height;
    const g = c.getContext("2d"); g.translate(c.width / 2, c.height / 2); g.rotate((deg * Math.PI) / 180); g.drawImage(im, -im.width / 2, -im.height / 2);
    res(c.toDataURL("image/png")); }; im.src = src; });
}
function renderEdfPanel() {
  const r = S.inspect.edf; $("#edf-panel").hidden = false;
  $("#edf-badge").textContent = T("loaded");
  const dl = $("#edf-info"); dl.innerHTML = "";
  for (const [k, v] of [["file", r.name], ["duration", mmss(r.duration_s)], ["fs", `${Math.round(r.info.sfreq)} Hz`], ["channels", r.info.n_channels_file]])
    dl.append(el("dt", {}, T(k)), el("dd", {}, v));
  api(`/api/trace/${r.rec_id}?start=0&dur=10`).then((tr) => drawTrace($("#edf-mini"), tr, [], 0.7)).catch(() => {});
}

/* ---------------- ritaglio ---------------- */
function placeCrop() {
  const b = $("#crop-box"), [x0, y0, x1, y1] = S.crop;
  Object.assign(b.style, { left: x0 * 100 + "%", top: y0 * 100 + "%", width: (x1 - x0) * 100 + "%", height: (y1 - y0) * 100 + "%" });
}
function initCrop() {
  const wrap = $("#crop-wrap"), box = $("#crop-box");
  let drag = null;
  box.addEventListener("pointerdown", (ev) => {
    const r = wrap.getBoundingClientRect();
    const h = ev.target.classList.contains("h") ? [...ev.target.classList].find((c) => c.length === 2) : "move";
    drag = { h, x: ev.clientX, y: ev.clientY, c: [...S.crop], w: r.width, hh: r.height };
    box.setPointerCapture(ev.pointerId); ev.preventDefault();
  });
  box.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const dx = (ev.clientX - drag.x) / drag.w, dy = (ev.clientY - drag.y) / drag.hh;
    let [x0, y0, x1, y1] = drag.c; const m = 0.06;
    if (drag.h === "move") { const w = x1 - x0, h = y1 - y0; x0 = Math.min(Math.max(0, x0 + dx), 1 - w); y0 = Math.min(Math.max(0, y0 + dy), 1 - h); x1 = x0 + w; y1 = y0 + h; }
    else { if (drag.h.includes("w")) x0 = Math.min(Math.max(0, x0 + dx), x1 - m); if (drag.h.includes("e")) x1 = Math.max(Math.min(1, x1 + dx), x0 + m);
           if (drag.h.includes("n")) y0 = Math.min(Math.max(0, y0 + dy), y1 - m); if (drag.h.includes("s")) y1 = Math.max(Math.min(1, y1 + dy), y0 + m); }
    S.crop = [x0, y0, x1, y1]; placeCrop();
  });
  box.addEventListener("pointerup", () => (drag = null));
  box.addEventListener("keydown", (ev) => {  // tastiera: frecce spostano, Shift+frecce ridimensionano
    const st = 0.01; let [x0, y0, x1, y1] = S.crop; const k = ev.key;
    if (!k.startsWith("Arrow")) return; ev.preventDefault();
    if (ev.shiftKey) { if (k === "ArrowRight") x1 = Math.min(1, x1 + st); if (k === "ArrowLeft") x1 = Math.max(x0 + .06, x1 - st);
      if (k === "ArrowDown") y1 = Math.min(1, y1 + st); if (k === "ArrowUp") y1 = Math.max(y0 + .06, y1 - st); }
    else { const w = x1 - x0, h = y1 - y0; if (k === "ArrowRight") x0 = Math.min(1 - w, x0 + st); if (k === "ArrowLeft") x0 = Math.max(0, x0 - st);
      if (k === "ArrowDown") y0 = Math.min(1 - h, y0 + st); if (k === "ArrowUp") y0 = Math.max(0, y0 - st); x1 = x0 + w; y1 = y0 + h; }
    S.crop = [x0, y0, x1, y1]; placeCrop();
  });
  $("#btn-crop-reset").addEventListener("click", () => { S.crop = [0, 0, 1, 1]; placeCrop(); });
  $("#btn-rot-l").addEventListener("click", () => { S.rotate = (S.rotate + 270) % 360; S.crop = [0, 0, 1, 1]; renderImagePanel(); });
  $("#btn-rot-r").addEventListener("click", () => { S.rotate = (S.rotate + 90) % 360; S.crop = [0, 0, 1, 1]; renderImagePanel(); });
}

/* ---------------- analisi ---------------- */
function toolsParam() { return "full"; }   // ALMA-EEG esegue sempre l'analisi completa
async function startAnalysis(force = false) {
  const jobs = [];
  try {
    if (S.inspect.edf) {
      const fd = new FormData(); fd.append("rec_id", S.inspect.edf.rec_id); fd.append("tools", toolsParam()); fd.append("lang", S.lang);
      fd.append("use_signal", String($("#use-signal").checked));
      jobs.push({ kind: "edf", ...(await api("/api/analyze", { method: "POST", body: fd })) });
    }
    if (S.inspect.image) {
      const fd = new FormData(); fd.append("file", S.files.image); fd.append("tools", toolsParam()); fd.append("lang", S.lang);
      fd.append("seconds", $("#seconds").value); fd.append("page", String(S.page)); fd.append("force", String(force)); fd.append("rotate", String(S.rotate));
      const full = S.crop.every((v, i) => v === [0, 0, 1, 1][i]); if (!full) fd.append("crop", JSON.stringify(S.crop));
      jobs.push({ kind: "image", ...(await api("/api/analyze", { method: "POST", body: fd })) });
    }
  } catch (e) { toast(errMsg(e), 5000); return; }
  S.jobs = jobs; S.results = []; S.active = 0; $("#model-select").disabled = true;
  enterProcessing(); pollJobs(Date.now());
}
async function pollJobs(t0) {
  let done = 0, prog = 0, stage = "queued";
  const out = [];
  for (const j of S.jobs) {
    const r = await api(`/api/job/${j.job_id}`).catch(() => null);
    if (!r) continue; out.push({ ...j, ...r });
    if (["done", "error", "cancelled"].includes(r.state)) done++;
    prog += r.state === "done" ? 1 : r.progress; if (r.state === "running") stage = r.stage;
  }
  const f = prog / Math.max(S.jobs.length, 1);
  W.target = f; renderProcSteps(stage);
  $("#bar-fill").style.width = (100 * f).toFixed(1) + "%"; $("#bar").setAttribute("aria-valuenow", String(Math.round(100 * f)));
  try { S.status = await api("/api/status"); renderStatus(); } catch (e) { /* ignora */ }
  const reloading = S.status && S.status.engine && S.status.engine.reloading;
  $("#stage").textContent = reloading ? T("reloadingModel") : T("stage_" + stage);
  const el_ = (Date.now() - t0) / 1000;
  $("#eta").textContent = f > 0.05 && f < 1 ? `${T("remaining")}: ~${Math.max(1, Math.round(el_ * (1 - f) / f))} ${T("seconds_short")}` : "";
  if (done < S.jobs.length) { setTimeout(() => pollJobs(t0), 500); return; }
  $("#model-select").disabled = false;
  S.results = out;
  const ok = out.filter((r) => r.state === "done");
  if (!ok.length) {
    await exitProcessing();
    if (out.every((r) => r.state === "cancelled")) { resetNew(); return; }
    return showError(out.find((r) => r.error) || {});
  }
  S.active = Math.max(0, out.findIndex((r) => r.state === "done"));
  for (const r of ok) r.report = await api(`/api/job/${r.job_id}/report?lang=${S.lang}`);
  W.target = 1; renderProcSteps("done"); await new Promise((res) => setTimeout(res, 750));   // la percentuale arriva al 100% prima di cambiare schermata
  await exitProcessing();
  S.viewerTool = null; show("results"); renderResults();
}
function showError(r) {
  document.body.classList.remove("focus"); show("new"); $("#adjust").hidden = false;
  const e = r.error || {}; toast(errMsg(e), 7000);
  if (e.code === "not_eeg" && S.mode === "pro") {
    const c = el("div", { class: "card error-card" }, icon("triangle-alert"), el("div", {}, el("strong", {}, T("errTitle")), el("p", {}, errMsg(e)),
      el("button", { class: "btn btn-secondary btn-sm", type: "button", onclick: () => { c.remove(); startAnalysis(true); } }, T("forceRun"))));
    $("#img-panel").before(c);
  }
}

/* ---------------- onda animata ---------------- */
/* ---------------- elaborazione: il caricamento si trasforma in un tracciato EEG che scorre ---------------- */
const W = { raf: 0, target: 0, shown: 0, t0: 0, chans: [], maxIdx: -1 };
const PROC_ITEMS = [["ied", ["ied", "ied_signal"]], ["loc", ["loc"]], ["sz", ["sz"]], ["abn", ["abn"]], ["iiic", ["iiic"]]];
function renderProcSteps(stage) {
  const idx = PROC_ITEMS.findIndex(([, st]) => st.includes(stage));
  if (idx > W.maxIdx) W.maxIdx = idx;
  const box = $("#proc-steps");
  if (!box.children.length) box.replaceChildren(...PROC_ITEMS.map(([k]) => el("li", { "data-k": k }, el("span", { class: "pdot", "aria-hidden": "true" }), T("t_" + k))));
  [...box.children].forEach((li, i) => li.dataset.state = stage === "done" || i < W.maxIdx ? "done" : i === idx ? "active" : "");
}
const reduceMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
function enterProcessing() {
  const home = $(".home"), drop = $("#drop"), proc = $("#processing");
  home.classList.add("busy"); W.target = 0; W.shown = 0; W.maxIdx = -1; $("#proc-steps").replaceChildren(); renderProcSteps("queued");
  $("#h-new").textContent = T("analyzing"); document.body.classList.add("focus");
  $("#stage").textContent = T("stage_queued"); $("#eta").textContent = ""; $("#bar-fill").style.width = "0%";
  drop.classList.add("morph");
  setTimeout(() => { drop.hidden = true; drop.classList.remove("morph"); proc.hidden = false; proc.classList.add("enter"); startWave(); }, reduceMotion() ? 0 : 380);
}
function exitProcessing() {
  return new Promise((res) => {
    const proc = $("#processing"); proc.classList.add("leave");
    setTimeout(() => { stopWave(); proc.hidden = true; proc.classList.remove("enter", "leave"); $("#drop").hidden = false; $(".home").classList.remove("busy"); $("#h-new").textContent = T("homeTitle"); res(); }, reduceMotion() ? 0 : 320);
  });
}
function startWave() {
  const c = $("#wave-canvas"), dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth || 700, hgt = c.clientHeight || 220;
  c.width = Math.round(w * dpr); c.height = Math.round(hgt * dpr);
  const g = c.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  const n = 8; W.chans = Array.from({ length: n }, (_, i) => ({ ph: Math.random() * 6, f1: 0.045 + 0.02 * Math.random(), f2: 0.11 + 0.05 * Math.random(),
    spikes: Array.from({ length: 3 }, () => Math.random() * 2400), amp: 0.8 + 0.4 * Math.random(), i }));
  W.t0 = performance.now();
  const frame = (now) => {
    const t = reduceMotion() ? 0 : (now - W.t0) / 1000;
    W.shown += (W.target - W.shown) * (reduceMotion() ? 1 : 0.08);
    $("#proc-pct").textContent = String(Math.min(100, Math.round(100 * W.shown)));
    drawWave(g, w, hgt, t, W.shown);
    W.raf = requestAnimationFrame(frame);
  };
  cancelAnimationFrame(W.raf); W.raf = requestAnimationFrame(frame);
}
function stopWave() { cancelAnimationFrame(W.raf); }
function drawWave(g, w, h, t, p) {
  const prim = cssVar("--primary"), dim = cssVar("--text-3"), grid = cssVar("--grid") || cssVar("--border");
  g.clearRect(0, 0, w, h);
  g.strokeStyle = grid; g.lineWidth = 1; g.globalAlpha = 0.5;           // griglia leggera, come la carta EEG
  for (let x = 0; x < w; x += 40) { g.beginPath(); g.moveTo(x + 0.5, 0); g.lineTo(x + 0.5, h); g.stroke(); }
  g.globalAlpha = 1;
  const scan = p * w, rows = W.chans.length, lh = h / rows, scroll = t * 70;
  for (const ch of W.chans) {
    const y0 = lh * (ch.i + 0.5);
    for (const part of [0, 1]) {                                       // 0 = già elaborato (colore pieno), 1 = da elaborare (attenuato)
      g.save(); g.beginPath(); g.rect(part ? scan : 0, 0, part ? w - scan : scan, h); g.clip();
      g.strokeStyle = part ? dim : prim; g.lineWidth = part ? 1.2 : 1.7; g.globalAlpha = part ? 0.7 : 1;
      g.beginPath();
      for (let x = 0; x <= w; x += 2) {
        const u = x + scroll;
        let y = Math.sin(u * ch.f1 + ch.ph) * 5 * ch.amp + Math.sin(u * ch.f2 + ch.ph * 2) * 2.6 + Math.sin(u * 0.31 + ch.i) * 1.2;
        for (const s of ch.spikes) { const d = ((u - s) % 2400 + 2400) % 2400; if (d < 14) y -= (d < 5 ? d / 5 : 1 - (d - 5) / 9) * lh * 0.42; }
        x ? g.lineTo(x, y0 + y) : g.moveTo(x, y0 + y);
      }
      g.stroke(); g.restore();
    }
  }
  if (p > 0 && p < 1) {                                                // linea di scansione
    const grad = g.createLinearGradient(scan - 40, 0, scan, 0); grad.addColorStop(0, "transparent"); grad.addColorStop(1, prim);
    g.globalAlpha = 0.18; g.fillStyle = grad; g.fillRect(scan - 40, 0, 40, h); g.globalAlpha = 1;
    g.fillStyle = prim; g.fillRect(scan - 1, 0, 2, h);
  }
}

/* ---------------- risultati ---------------- */
function cur() { return S.results[S.active]; }
function renderResults() {
  const r = cur(); if (!r) return;
  const tabs = $("#input-tabs"); tabs.innerHTML = ""; const ok = S.results.filter((x) => x.state === "done");
  tabs.hidden = ok.length < 2;
  S.results.forEach((x, i) => { if (x.state !== "done") return;
    tabs.append(el("button", { class: "tab", role: "tab", "aria-selected": String(i === S.active), onclick: () => { S.active = i; S.viewerTool = null; renderResults(); } },
      icon(x.kind === "edf" ? "activity" : "image"), " ", T(x.kind === "edf" ? "inputSignal" : "inputImage"))); });
  if (S.mode === "simple") renderSimple(r); else renderPro(r);
}
function verdictPill(v) { return el("span", { class: "verdict v-" + v }, T("v_" + v)); }
function renderPro(r) {
  const res = r.result, lvl = res.summary.level;
  // sintesi: la valutazione di ALMA-EEG, strumento per strumento, in primo piano
  const ban = $("#banner"); ban.className = "summary lv-" + lvl; ban.innerHTML = "";
  const tiles = r.report.findings.map((f, i) => {
    const v = f.verdict || "info";
    const b = el("button", { class: "vtile v-" + v, type: "button",
      onclick: () => { if (["ied", "sz", "abn"].includes(f.tool) && res.tools[f.tool] && res.tools[f.tool].windows) S.viewerTool = f.tool;
        renderPro(r); const c = document.getElementById("tc-" + f.tool); if (c) { c.scrollIntoView({ behavior: "smooth", block: "center" }); c.classList.add("flash"); setTimeout(() => c.classList.remove("flash"), 1200); } } },
      el("span", { class: "vt-top" }, icon(TOOL_ICON[f.tool] || "info"), el("span", { class: "vt-name" }, f.label), f.experimental ? el("span", { class: "vt-exp" }, T("experimental")) : null),
      el("span", { class: "vt-verdict" }, f.verdict ? T("v_" + f.verdict) : T("v_info")),
      el("span", { class: "vt-text" }, f.text));
    b.style.setProperty("--d", `${i * 70}ms`);
    return b;
  });
  ban.append(
    el("div", { class: "summary-head" }, el("span", { class: "bic" }, icon(lvl === "green" ? "circle-check" : lvl === "red" ? "triangle-alert" : "circle-help")),
      el("div", {}, el("p", { class: "eyebrow" }, T("summaryEyebrow")), el("h2", {}, T("banner_" + lvl)))),
    el("div", { class: "vgrid" }, ...tiles));
  // schede strumenti
  const box = $("#tool-cards"); box.innerHTML = "";
  for (const t of TOOLS) if (res.tools[t]) box.append(toolCard(t, res.tools[t], res));
  // episodi
  const evs = [];
  if (res.kind === "edf") { for (const t of ["ied", "sz"]) for (const e of (res.tools[t] && res.tools[t].events) || []) evs.push({ ...e, t }); }
  $("#events-card").hidden = !evs.length;
  const tb = $("#events-table"); tb.innerHTML = "";
  tb.append(el("thead", {}, el("tr", {}, el("th", {}, T("kind")), el("th", {}, T("start")), el("th", {}, T("end")), el("th", {}, T("prob")))));
  const body = el("tbody");
  evs.sort((a, b) => a.start - b.start).forEach((e) => body.append(el("tr", { class: "clickable", tabindex: "0",
    onclick: () => jumpTo(e.t, e.start), onkeydown: (ev) => ev.key === "Enter" && jumpTo(e.t, e.start) },
    el("td", {}, T("t_" + e.t)), el("td", {}, mmss(e.start)), el("td", {}, mmss(e.end)), el("td", {}, fmt(e.p_max)))));
  tb.append(body);
  $("#report-text").value = r.report.text;
  // visualizzatore
  const vt = $("#viewer-tabs"); vt.innerHTML = "";
  const avail = TOOLS.filter((t) => res.tools[t] && res.tools[t].windows && ["ied", "sz", "abn"].includes(t));
  if (!S.viewerTool || !avail.includes(S.viewerTool)) S.viewerTool = avail[0] || null;
  for (const t of avail) vt.append(el("button", { class: "tab", role: "tab", "aria-selected": String(t === S.viewerTool), onclick: () => { S.viewerTool = t; renderPro(r); } }, T("t_" + t)));
  $("#legend").innerHTML = "";
  for (const [c, k] of [["var(--bad)", "legPos"], ["var(--warn)", "legUnc"], ["var(--ok)", "legNeg"]]) { const i = el("i"); i.style.background = c; $("#legend").append(el("span", {}, i, T(k))); }
  drawViewer();
}
function toolCard(t, b, res) {
  const card = el("div", { class: "card tcard", id: "tc-" + t });
  const top = el("div", { class: "tcard-top" }, el("span", { class: "tic" }, icon(TOOL_ICON[t])), el("h3", {}, T("t_" + t)));
  if (b.experimental) top.append(el("span", { class: "badge badge-exp" }, T("experimental")));
  card.append(top);
  const rel = S.status && S.status.reliability;
  if (["ied", "sz", "abn"].includes(t)) {
    top.append(verdictPill(b.verdict));
    const key = b.threshold_key || t, band = (S.status && S.status.reliability && thresholdsBand(key)) || null;
    const p = t === "abn" ? b.p_mean : b.p_max;
    const bar = el("div", { class: "pbar", role: "img", "aria-label": `${T(t === "abn" ? "meanProb" : "maxProb")} ${fmt(p)}` });
    if (band) { const bd = el("span", { class: "band" }); bd.style.left = band[0] * 100 + "%"; bd.style.width = (band[1] - band[0]) * 100 + "%"; bd.title = T("uncertainBand"); bar.append(bd); }
    const mk = el("span", { class: "mark" }); mk.style.left = p * 100 + "%"; bar.append(mk);
    card.append(el("div", { class: "small" }, `${T(t === "abn" ? "meanProb" : "maxProb")}: `, el("b", {}, fmt(p))), bar, el("div", { class: "pscale" }, el("span", {}, "0"), el("span", {}, "0,5"), el("span", {}, "1")));
    const meta = el("div", { class: "metric-row" });
    meta.append(el("span", {}, el("b", {}, b.windows.length), " " + T("windows")));
    if (b.n_positive != null) meta.append(el("span", {}, el("b", {}, b.n_positive), " " + T("nPos")), el("span", {}, el("b", {}, b.n_uncertain), " " + T("nUnc")));
    if (b.per_min != null) meta.append(el("span", {}, el("b", {}, fmt(b.per_min)), " " + T("episodes") + T("perMin")));
    if (t === "ied" && res.kind === "edf") meta.append(el("span", {}, T(b.fused ? "fused" : "vision")));
    card.append(meta);
    const rr = rel && rel[key];
    if (rr) card.append(el("div", { class: "metric-row" }, el("span", {}, T("measured") + ":"), el("span", {}, "AUROC ", el("b", {}, fmt(rr.auroc))),
      el("span", {}, T("sens") + " ", el("b", {}, pct(rr.sensitivity))), el("span", {}, T("spec") + " ", el("b", {}, pct(rr.specificity)))));
  } else {
    if (b.skipped) { card.append(el("p", { class: "small" }, T("notEval"))); return card; }
    top.append(el("span", { class: "verdict v-info" }, T((t === "loc" ? "loc_" : "iiic_") + b.top)));
    const dist = el("div", { class: "dist" });
    b.keys.forEach((k, i) => { const tr = el("span"); tr.style.width = Math.round(100 * b.distribution[i]) + "%";
      dist.append(el("div", { class: "dist-row" }, el("span", {}, T((t === "loc" ? "loc_" : "iiic_") + k)), el("span", { class: "track" }, tr), el("span", { class: "val" }, pct(b.distribution[i])))); });
    card.append(dist);
    const rr = rel && rel[t];
    if (rr) card.append(el("div", { class: "metric-row" }, el("span", {}, T("measured") + ":"), el("span", {}, T("bacc") + " ", el("b", {}, fmt(rr.balanced_accuracy)))));
  }
  return card;
}
function thresholdsBand(key) { return S.status && S.status.bands && S.status.bands[key]; }

/* ---------------- visualizzatore ---------------- */
let traceCache = null;
function drawViewer() {
  const r = cur(); if (!r || S.mode !== "pro") return;
  const v = $("#viewer"); v.innerHTML = "";
  const res = r.result, tool = S.viewerTool, blk = tool && res.tools[tool];
  if (res.kind === "image") {
    const wrap = el("div", { class: "img-viewer" }); const img = el("img", { alt: T("viewer") }); img.src = "data:image/png;base64," + res.preview; wrap.append(img);
    const hl = el("div", { class: "hl" }); wrap.append(hl);
    v.append(wrap);
    if (blk && blk.windows) {  // traccia temporale: una riga per finestre sovrapposte, evidenzia la zona sull'immagine
      const rows = blk.windows.length > 1 && blk.windows[1].start < blk.windows[0].end ? 2 : 1;
      const track = el("div", { class: "wtrack" }); track.style.height = (rows * 20 + 26) + "px";
      blk.windows.forEach((w, i) => {
        const d = el("div", { class: "win " + ({ positive: "pos", uncertain: "unc", negative: "neg" })[w.verdict], tabindex: "0",
          "aria-label": `${fmt(w.start, 0)}–${fmt(w.end, 0)} s · ${T("prob")} ${fmt(w.p)} · ${T("v_" + w.verdict)}` });
        d.style.left = `calc(${(w.start / res.seconds) * 100}% + 2px)`; d.style.width = `calc(${((w.end - w.start) / res.seconds) * 100}% - 4px)`;
        d.style.top = (4 + (i % rows) * 20) + "px";
        const on = () => { hl.style.left = (w.start / res.seconds) * 100 + "%"; hl.style.width = ((w.end - w.start) / res.seconds) * 100 + "%"; hl.classList.add("on"); };
        const off = () => hl.classList.remove("on");
        d.addEventListener("pointerenter", on); d.addEventListener("pointerleave", off); d.addEventListener("focus", on); d.addEventListener("blur", off);
        tip(d, `${fmt(w.start, 0)}–${fmt(w.end, 0)} s · ${T("prob")} ${fmt(w.p)} · ${T("v_" + w.verdict)}`);
        track.append(d);
      });
      const axis = el("div", { class: "axis" }); axis.style.position = "absolute"; axis.style.left = "0"; axis.style.right = "0"; axis.style.bottom = "0";
      for (let k = 0; k <= 4; k++) axis.append(el("span", {}, fmt((res.seconds * k) / 4, 0) + " s"));
      track.append(axis); v.append(track);
    }
    return;
  } else {
    const c = el("canvas", { class: "trace-canvas", "aria-label": T("viewer") });
    const tl = el("canvas", { class: "timeline", "aria-label": "Timeline", tabindex: "0" });
    const nav = el("div", { class: "trace-nav" },
      el("button", { class: "btn btn-secondary btn-sm", type: "button", onclick: () => loadTrace(S.tracePos - 10) }, icon("chevron-left"), T("prev")),
      el("span", { class: "time", id: "trace-time" }, ""),
      el("button", { class: "btn btn-secondary btn-sm", type: "button", onclick: () => loadTrace(S.tracePos + 10) }, T("next"), icon("chevron-right")));
    v.append(c, tl, nav);
    tl.addEventListener("click", (ev) => { const rr = tl.getBoundingClientRect(); loadTrace(((ev.clientX - rr.left) / rr.width) * res.duration_s - 5); });
    tl.addEventListener("keydown", (ev) => { if (ev.key === "ArrowRight") loadTrace(S.tracePos + 10); if (ev.key === "ArrowLeft") loadTrace(S.tracePos - 10); });
    loadTrace(S.tracePos, true);
  }
}
async function loadTrace(start, keep) {
  const r = cur(); if (!r || r.result.kind !== "edf") return;
  const dur = r.result.duration_s; start = Math.max(0, Math.min(start, Math.max(0, dur - 10)));
  S.tracePos = start;
  try {
    const tr = (keep && traceCache && traceCache.start === start && traceCache.rid === r.result.rec_ref) ? traceCache : await api(`/api/trace/${r.result.rec_ref}?start=${start}&dur=10`);
    traceCache = { ...tr, rid: r.result.rec_ref };
    const blk = S.viewerTool && r.result.tools[S.viewerTool];
    const c = document.querySelector(".trace-canvas"); if (!c) return;
    drawTrace(c, tr, blk ? blk.windows.filter((w) => w.end > start && w.start < start + 10) : [], 1);
    drawTimeline(document.querySelector(".timeline"), r.result, blk, start);
    const tt = document.getElementById("trace-time"); if (tt) tt.textContent = `${mmss(start)} – ${mmss(Math.min(start + 10, dur))} / ${mmss(dur)}`;
  } catch (e) { /* registrazione scaduta */ }
}
function cssVar(n) { return getComputedStyle(document.documentElement).getPropertyValue(n).trim(); }
function drawTrace(c, tr, wins, lw) {
  const dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr; const g = c.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
  const left = 76, n = tr.labels.length, rowH = H / (n + 0.5), dur = tr.dur;
  for (const w of wins) {  // fasce delle finestre valutate
    const x0 = left + ((Math.max(w.start, tr.start) - tr.start) / dur) * (W - left), x1 = left + ((Math.min(w.end, tr.start + dur) - tr.start) / dur) * (W - left);
    g.fillStyle = w.verdict === "positive" ? "rgba(185,28,28,.16)" : w.verdict === "uncertain" ? "rgba(180,83,9,.13)" : "rgba(0,0,0,0)";
    g.fillRect(x0, 0, x1 - x0, H);
  }
  g.strokeStyle = cssVar("--grid"); g.lineWidth = 1;
  for (let s = 0; s <= dur; s++) { const x = left + (s / dur) * (W - left); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, H); g.stroke(); }
  const all = tr.data.flat().map(Math.abs).sort((a, b) => a - b); const p99 = all[Math.floor(all.length * 0.99)] || 1;
  const gain = (rowH * 0.9) / p99;
  g.font = Math.max(8, Math.min(11, rowH * 0.8)) + "px Figtree, sans-serif"; g.fillStyle = cssVar("--text-3"); g.textBaseline = "middle";
  tr.data.forEach((ch, i) => {
    const y0 = rowH * (i + 0.75); g.fillText(tr.labels[i], 6, y0);
    g.beginPath(); g.strokeStyle = cssVar("--trace"); g.lineWidth = lw;
    ch.forEach((v, k) => { const x = left + (k / (ch.length - 1)) * (W - left), y = y0 - v * gain; k ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.stroke();
  });
}
function drawTimeline(c, res, blk, start) {
  if (!c) return; const dpr = window.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight;
  c.width = W * dpr; c.height = H * dpr; const g = c.getContext("2d"); g.scale(dpr, dpr);
  g.fillStyle = cssVar("--surface-2"); g.fillRect(0, 0, W, H);
  const dur = res.duration_s;
  if (blk) for (const w of blk.windows) {
    const x0 = (w.start / dur) * W, x1 = (w.end / dur) * W;
    g.fillStyle = w.verdict === "positive" ? cssVar("--bad") : w.verdict === "uncertain" ? cssVar("--warn") : cssVar("--ok");
    g.globalAlpha = w.verdict === "negative" ? 0.25 : 0.85; const h = Math.max(6, (H - 10) * w.p); g.fillRect(x0, H - h, Math.max(1, x1 - x0 - 0.5), h);
  }
  g.globalAlpha = 1; g.strokeStyle = cssVar("--primary"); g.lineWidth = 2; g.strokeRect((start / dur) * W, 1, (10 / dur) * W, H - 2);
}
function jumpTo(tool, t) { S.viewerTool = tool; renderPro(cur()); setTimeout(() => loadTrace(t - 2), 0); }
function tip(node, text) {
  let t = null;
  node.addEventListener("pointerenter", () => { t = el("div", { class: "tooltip" }, text); document.body.append(t); });
  node.addEventListener("pointermove", (e) => { if (t) { t.style.left = e.clientX + 12 + "px"; t.style.top = e.clientY + 12 + "px"; } });
  node.addEventListener("pointerleave", () => { t && t.remove(); t = null; });
}

/* ---------------- vista semplice ---------------- */
function renderSimple(r) {
  const res = r.result, lvl = res.summary.level, box = $("#simple-view"); box.innerHTML = "";
  const wrap = el("div", { class: "simple" });
  wrap.append(el("div", { class: "hero lv-" + lvl }, el("div", { class: "light", role: "img", "aria-label": lvl },
    icon(lvl === "green" ? "circle-check" : lvl === "red" ? "triangle-alert" : "circle-help")),
    el("div", {}, el("h2", {}, T("s_title_" + lvl)), el("p", {}, T("s_sub_" + lvl)))));
  const items = [];
  for (const t of ["ied", "sz", "abn"]) if (res.tools[t]) items.push(el("li", {}, T(`s_${t}_${({ positive: "pos", uncertain: "unc", negative: "neg" })[res.tools[t].verdict]}`)));
  wrap.append(el("div", { class: "card plain" }, el("h2", {}, T("s_what")), el("ul", {}, ...items)));
  wrap.append(el("div", { class: "card plain" }, el("h2", {}, T("s_next")), el("p", {}, T("s_next_" + lvl))));
  const key = res.tools.ied && res.tools.ied.fused ? "ied_fused" : "ied", rel = S.status && S.status.reliability && S.status.reliability[key];
  if (rel && res.tools.ied) wrap.append(el("div", { class: "card" }, el("h2", {}, T("s_trust")),
    el("div", { class: "trust" }, el("div", { class: "stat" }, el("div", { class: "big" }, `~${Math.round(100 * rel.sensitivity)}`), el("div", { class: "small" }, T("s_trust_sens"))),
      el("div", { class: "stat" }, el("div", { class: "big" }, `~${Math.round(100 * (1 - rel.specificity))}`), el("div", { class: "small" }, T("s_trust_spec")))),
    el("p", { class: "small", style: null }, T("s_trust_note"))));
  wrap.append(el("div", { class: "warnbox" }, icon("shield-check"), el("p", {}, T("disclaimer"))));
  wrap.append(el("div", { class: "simple-actions" },
    el("button", { class: "btn btn-primary", type: "button", onclick: exportPdf }, icon("download"), T("downloadPdf")),
    el("button", { class: "btn btn-ghost", type: "button", onclick: () => setMode("pro") }, icon("gauge"), T("tech"))));
  box.append(wrap);
}

/* ---------------- esportazione ---------------- */
async function exportPdf() {
  const r = cur(); if (!r) return;
  const text = S.mode === "pro" ? $("#report-text").value : "";
  const edited = text && text !== r.report.text ? text : "";
  try {
    if (window.pywebview && window.pywebview.api && window.pywebview.api.save_pdf) {
      const ok = await window.pywebview.api.save_pdf(r.job_id, S.lang, edited);
      if (ok) toast(T("saved"));
      return;
    }
    const fd = new FormData(); fd.append("lang", S.lang); fd.append("text", edited);
    const resp = await api(`/api/job/${r.job_id}/report.pdf`, { method: "POST", body: fd });
    const url = URL.createObjectURL(await resp.blob()); const a = el("a", { href: url, download: "referto-eeg.pdf" }); document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  } catch (e) { toast(T("pdfErr") + ": " + errMsg(e)); }
}

/* ---------------- avvio ---------------- */
async function init() {
  try { const r = await fetch("/assets/icons.svg"); $("#sprite").innerHTML = await r.text(); } catch (e) {}
  const drop = $("#drop"), input = $("#file-input");
  $("#btn-browse").addEventListener("click", (e) => { e.stopPropagation(); input.click(); });
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { addFiles([...input.files].slice(0, 2)); input.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles([...e.dataTransfer.files].slice(0, 2)));
  document.addEventListener("paste", (e) => { const f = [...(e.clipboardData && e.clipboardData.files || [])]; if (f.length && !$("#view-new").hidden) addFiles(f.slice(0, 1)); });
  document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  document.querySelectorAll(".nav-btn").forEach((b) => b.addEventListener("click", () => {
    if (b.disabled) return; show(b.dataset.nav); if (b.dataset.nav === "results") renderResults(); }));
  document.querySelectorAll(".theme-btn").forEach((b) => b.addEventListener("click", () => setTheme(b.dataset.themeSet)));
  document.querySelectorAll(".lang-btn").forEach((b) => b.addEventListener("click", async () => {
    S.lang = b.dataset.lang; localStorage.setItem("alma.lang", S.lang); applyI18n();
    for (const r of S.results.filter((x) => x.state === "done")) r.report = await api(`/api/job/${r.job_id}/report?lang=${S.lang}`);
    if (!$("#view-results").hidden) renderResults(); }));
  $("#model-select").addEventListener("change", (e) => switchModel(e.target.value));
  $("#btn-analyze").addEventListener("click", () => startAnalysis(false));
  $("#btn-cancel").addEventListener("click", () => S.jobs.forEach((j) => api(`/api/job/${j.job_id}/cancel`, { method: "POST" }).catch(() => {})));
  $("#btn-new").addEventListener("click", () => { resetNew(); show("new"); });
  $("#btn-back").addEventListener("click", () => { resetNew(); show("new"); });
  $("#btn-pdf").addEventListener("click", exportPdf);
  $("#btn-copy").addEventListener("click", async () => { try { await navigator.clipboard.writeText($("#report-text").value); toast(T("copied")); } catch (e) { $("#report-text").select(); document.execCommand("copy"); toast(T("copied")); } });
  $("#use-signal").addEventListener("change", renderTools);
  const setDur = (sec) => { $("#seconds").value = String(sec); localStorage.setItem("alma.seconds", String(sec));
    document.querySelectorAll(".dur-btn").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.sec === String(sec)))); };
  document.querySelectorAll(".dur-btn").forEach((b) => b.addEventListener("click", (e) => { e.stopPropagation(); setDur(b.dataset.sec); }));
  $("#seconds").addEventListener("change", () => setDur($("#seconds").value));
  setDur(localStorage.getItem("alma.seconds") || "10");
  const setIdle = async (m) => {
    document.querySelectorAll(".idle-btn").forEach((b) => b.setAttribute("aria-checked", String(b.dataset.min === String(m))));
    localStorage.setItem("alma.idle", String(m));
    try { const fd = new FormData(); fd.append("minutes", String(m)); await api("/api/idle", { method: "POST", body: fd }); } catch (e) { /* riprova al prossimo avvio */ }
  };
  document.querySelectorAll(".idle-btn").forEach((b) => b.addEventListener("click", () => setIdle(b.dataset.min)));
  setIdle(localStorage.getItem("alma.idle") || "10");
  window.addEventListener("resize", () => { if (!$("#view-results").hidden) drawViewer(); });
  S.lang = localStorage.getItem("alma.lang") || S.lang;
  setTheme(localStorage.getItem("alma.theme") || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"));
  setMode(localStorage.getItem("alma.mode") || "pro");
  initCrop(); applyI18n(); pollStatus();
  const h = location.hash.slice(1); if (["settings", "credits"].includes(h)) show(h);
}
document.addEventListener("DOMContentLoaded", init);
