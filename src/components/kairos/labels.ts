/**
 * The words the interface puts around an answer, in the language of that answer.
 *
 * The site's own chrome (menus, settings, starters) stays in English. What frames one answer (its role, the
 * automatic review, the run line, the details and the table headers) follows the language the engine answered
 * in, so a Greek answer is not wrapped in English labels. Values are never translated here.
 */
export type Lang = "el" | "en";

export const LABELS = {
  en: {
    question: "Question",
    analysis: "Analysis",
    noAnswer: "Could not answer",
    rerouted: "Rerouted from",
    review: "Automatic review",
    verdict: {
      sound: "sound",
      sound_with_disclosed_limits: "sound, with declared limits",
      incomplete: "incomplete execution",
      unsupported: "unsupported request",
      partial: "partial",
      failed: "failed",
      questionable: "questionable",
    } as Record<string, string>,
    stance: "Stance",
    leastBad: "Least-bad",
    details: "Analysis details",
    routedTo: "Routed to",
    model: "Model",
    table: "Result table",
    moreRows: "more rows",
    by: "by",
    job: "Job",
    request: "Request",
    revision: "Revision",
    unknown: "unknown",
    none: "none",
    jobId: "Job ID",
    requestId: "Request ID",
    byClient: "set by the client",
    serviceRevision: "Service revision",
    codeCommit: "Code commit",
    quarter: "Reference quarter",
    generated: "Generated",
    forecastModel: "Forecast model",
    weights: "weights",
    crisisIndex: "Crisis index",
    dataThrough: "data through",
    liveSources: "Live sources",
    noAnswerSources: "Sources without an answer",
    excludedSources: "Answered but not in the index",
    reusedSources: "Last download used for",
    commitSource: {} as Record<string, string>,
    why: {} as Record<string, string>,
  },
  el: {
    question: "Ερώτηση",
    analysis: "Ανάλυση",
    noAnswer: "Δεν δόθηκε απάντηση",
    rerouted: "Άλλαξε ροή από",
    review: "Αυτόματος έλεγχος",
    verdict: {
      sound: "χωρίς κενά",
      sound_with_disclosed_limits: "χωρίς κενά στα υποστηριζόμενα, με δηλωμένα όρια",
      incomplete: "η εκτέλεση δεν ολοκληρώθηκε",
      unsupported: "μη υποστηριζόμενο αίτημα",
      partial: "ελλιπής",
      failed: "χωρίς αποτέλεσμα",
      questionable: "αμφίβολη επιλογή ροής",
    } as Record<string, string>,
    stance: "Στάση",
    leastBad: "Λιγότερο δυσμενής",
    details: "Στοιχεία της ανάλυσης",
    routedTo: "Δρομολόγηση",
    model: "Γλωσσικό μοντέλο",
    table: "Πίνακας αποτελεσμάτων",
    moreRows: "ακόμη γραμμές",
    by: "ανά",
    job: "Εκτέλεση",
    request: "Αίτημα",
    revision: "Έκδοση υπηρεσίας",
    unknown: "άγνωστο",
    none: "καμία",
    jobId: "Κωδικός εκτέλεσης (job ID)",
    requestId: "Κωδικός αιτήματος (request ID)",
    byClient: "ορίστηκε από τον πελάτη",
    serviceRevision: "Έκδοση υπηρεσίας (revision)",
    codeCommit: "Έκδοση κώδικα (commit)",
    quarter: "Τρίμηνο αναφοράς",
    generated: "Ώρα παραγωγής",
    forecastModel: "Μοντέλο πρόβλεψης",
    weights: "βάρη",
    crisisIndex: "Δείκτης κρίσης",
    dataThrough: "δεδομένα έως",
    liveSources: "Ζωντανές πηγές",
    noAnswerSources: "Πηγές που δεν απάντησαν",
    excludedSources: "Απάντησαν αλλά δεν μπήκαν στον δείκτη",
    reusedSources: "Χρησιμοποιήθηκε η τελευταία λήψη για",
    commitSource: {
      "image build": "από τη δημιουργία του image",
      "local git checkout": "από το τοπικό αποθετήριο",
    } as Record<string, string>,
    why: {
      "answered inline, without a background job": "η απάντηση δόθηκε χωρίς εργασία παρασκηνίου",
      "not run inside an HTTP request": "δεν εκτελέστηκε μέσα σε αίτημα HTTP",
      "not running on Cloud Run": "δεν εκτελείται στο Cloud Run",
      "the build did not record a commit": "η δημιουργία του image δεν κατέγραψε commit",
    } as Record<string, string>,
  },
} as const;

const COLUMNS_EL: Record<string, string> = {
  sector: "Κλάδος",
  name: "Ονομασία",
  country: "Χώρα",
  pair: "Ζεύγος",
  voc: "Τύπος VoC",
  mean_drawdown: "Μέση πτώση",
  resilience_score: "Βαθμολογία ανθεκτικότητας",
  resilience_mean: "Μέση ανθεκτικότητα",
  recovery_score: "Βαθμολογία ανάκαμψης",
  mean_recovery_q: "Τρίμηνα ανάκαμψης",
  r2: "R²",
  n_regression: "n παλινδρόμησης",
  n_countries: "Χώρες",
  n_countries_resilience: "Χώρες (ανθεκτικότητα)",
  n_countries_capital_labour: "Χώρες (κεφάλαιο–εργασία)",
  n_crises_covered: "Κρίσεις",
  co_movement: "Κοινή κίνηση",
  capital_growth: "Ρυθμός κεφαλαίου",
  employment_growth: "Ρυθμός απασχόλησης",
  hours_growth: "Ρυθμός ωρών",
  value_added_growth: "Ρυθμός προστιθέμενης αξίας",
  risk: "Δείκτης κινδύνου",
  hhi: "HHI",
  growth: "Πρόβλεψη ανάπτυξης",
  crisis_prob: "Πιθανότητα κρίσης",
  static_npv: "Στατική NPV",
  expanded_npv: "Διευρυμένη NPV",
  "option_premium_%": "Αξία δικαιωμάτων (%)",
  payback_years: "Έτη απόσβεσης",
  amplification: "Ενίσχυση κρίσης",
  corr: "Συσχέτιση",
  model: "Υπόδειγμα",
  base_NPV: "NPV βάσης",
  stressed_NPV: "NPV υπό πίεση",
  delta_pct: "Μεταβολή (%)",
  investment_trend: "Ρυθμός πραγματικών επενδύσεων",
  measure_trend: "Ρυθμός του άλλου μεγέθους",
  n_countries_trend: "Χώρες (ρυθμοί)",
  growth_correlation: "Συσχέτιση ρυθμών",
  fe_loglog_elasticity: "Ελαστικότητα",
  fe_within_r2: "R² εντός χωρών",
  n_obs: "Παρατηρήσεις",
  n_loglog: "Παρατηρήσεις ελαστικότητας",
  years: "Έτη",
  lowest: "Χαμηλότερη χώρα",
  lowest_trend: "Χαμηλότερος ρυθμός",
  highest: "Υψηλότερη χώρα",
  highest_trend: "Υψηλότερος ρυθμός",
};

// the same names after "ανά", where Greek needs another case
const AFTER_BY_EL: Record<string, string> = {
  sector: "κλάδο",
  country: "χώρα",
  pair: "ζεύγος",
  voc: "τύπο VoC",
  model: "υπόδειγμα",
};

/** "Μέση πτώση ανά κλάδο" / "mean_drawdown by sector": the caption of a chart. */
export const chartCaption = (y: string, x: string, lang: Lang) => ({
  name: columnLabel(y, lang),
  by: `${LABELS[lang].by} ${lang === "el" ? (AFTER_BY_EL[x] ?? columnLabel(x, lang)) : x}`,
});

/** A column's header: the engine's own key, or its Greek name in a Greek answer. An unknown key stays as it is. */
export const columnLabel = (key: string, lang: Lang) =>
  lang === "el" ? (COLUMNS_EL[key] ?? key) : key;

/** The language of an answer: what the engine recorded, else the script of the text itself. */
export const answerLang = (coverage?: { language?: string } | null, text?: string | null): Lang =>
  coverage?.language === "el" || coverage?.language === "en"
    ? coverage.language
    : /[Α-Ωα-ωΆ-ώ]{3,}/.test(text ?? "")
      ? "el"
      : "en";
