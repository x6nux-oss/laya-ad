import { useState } from "react"
import { Send } from "lucide-react"
import { Button } from "@/components/ui/button"
import { ApiError } from "./api"
import { apiErrorMessage, useI18n, type Locale, type MessageKey } from "./i18n"

type Prediction = { answers: Record<string, unknown>; model: string; usage: { input_tokens: number; output_tokens: number } }

const decisionModel = "laya-ad-v3.0"

const englishExample = {
  model: decisionModel,
  state: { message: { text: "Earn money with paid orders! Contact us to sign up." } },
  questions: {
    is_ad: { type: "choice", instructions: "Is this message an advertisement or solicitation?", criteria: { ad: "Advertisement or solicitation", clean: "Normal conversation" } },
    severity: { type: "score", instructions: "Assess the threat level", criteria: ["Harmless", "Mild promotion", "Clear solicitation", "Scam, sexual content, or malicious spam"] },
  },
}

const chineseExample = {
  model: decisionModel,
  state: { message: { text: "兼职刷单，日结返佣，私聊报名！" } },
  questions: {
    is_ad: { type: "choice", instructions: "当前消息是否为广告或引流？", criteria: { ad: "广告或招揽", clean: "正常交流" } },
    severity: { type: "score", instructions: "评估威胁程度", criteria: ["无害", "轻度推广", "明显引流", "诈骗、色情或恶意刷屏"] },
  },
}

const traditionalExample = {
  model: decisionModel,
  state: { message: { text: "兼職刷單，日結返佣，私聊報名！" } },
  questions: {
    is_ad: { type: "choice", instructions: "目前訊息是否為廣告或引流？", criteria: { ad: "廣告或招攬", clean: "正常交流" } },
    severity: { type: "score", instructions: "評估威脅程度", criteria: ["無害", "輕度推廣", "明顯引流", "詐騙、色情或惡意洗版"] },
  },
}

export function decisionExample(locale: Locale) {
  return locale === "en" ? englishExample : locale === "zh-TW" ? traditionalExample : chineseExample
}

export function Playground({ run, availableModels }: { run: (body: string) => Promise<Prediction>; availableModels: string[] }) {
  const { t, locale } = useI18n()
  const [raw, setRaw] = useState(() => JSON.stringify(decisionExample(locale), null, 2))
  const [result, setResult] = useState<Prediction | null>(null)
  const [error, setError] = useState<MessageKey | ApiError | null>(null)
  const [busy, setBusy] = useState(false)
  const modelAvailable = availableModels.includes(decisionModel)

  function setJson(value: string) {
    setRaw(value)
    setResult(null)
    setError(null)
  }

  function loadExample(language: Locale) {
    setJson(JSON.stringify(decisionExample(language), null, 2))
  }

  async function submit() {
    if (busy || !modelAvailable) return
    setError(null)
    setResult(null)
    let request: unknown
    try { request = JSON.parse(raw) } catch { return setError("playgroundInvalidJson") }
    if (!request || typeof request !== "object" || Array.isArray(request)) return setError("playgroundInvalidObject")
    if (!("model" in request) || request.model !== decisionModel) return setError("playgroundRequiredModel")
    setBusy(true)
    try {
      setResult(await run(raw))
    } catch (cause) {
      setError(cause instanceof ApiError ? cause : "errorGeneric")
    } finally { setBusy(false) }
  }

  return <>
    <div className="page-title"><div><h1>{t("playground")}</h1><p>{t("playgroundDescription")}</p></div></div>
    <div className="playground-layout">
      <div className="playground-editor">
        <div className="playground-toolbar">
          <code>{decisionModel}</code>
          <div className="sample-actions"><button type="button" disabled={busy} onClick={() => loadExample("en")}>{t("englishExample")}</button><button type="button" disabled={busy} onClick={() => loadExample(locale === "zh-TW" ? locale : "zh-CN")}>{t("chineseExample")}</button></div>
        </div>
        <div className="playground-raw">
          {!modelAvailable && <p className="form-error" role="status">{t("playgroundModelUnavailable")}</p>}
          <label htmlFor="playground-request-json">{t("requestJson")}</label>
          <div className="playground-section-head"><p id="playground-model-hint">{t("playgroundDecisionLimits")} {t("playgroundQuestionTypes")}</p></div>
          <textarea id="playground-request-json" spellCheck={false} value={raw} readOnly={busy} aria-describedby="playground-model-hint" onChange={event => setJson(event.target.value)} />
        </div>
        <div className="playground-submit">{error ? <p className="form-error" role="alert">{error instanceof ApiError ? apiErrorMessage(error.code, t) : t(error)}</p> : null}<Button type="button" onClick={submit} disabled={busy || !modelAvailable}><Send size={16} aria-hidden="true" />{busy ? t("runningInference") : t("runInference")}</Button></div>
      </div>
      <aside className="playground-output" aria-live="polite" aria-busy={busy}><div className="playground-output-head"><h2>{t("response")}</h2>{result?.model ? <span>{result.model}</span> : null}</div>
        {result ? <><div className="playground-usage"><span>{t("inputTokens")} <strong>{result.usage?.input_tokens ?? 0}</strong></span><span>{t("outputTokens")} <strong>{result.usage?.output_tokens ?? 0}</strong></span></div><div className="playground-answer-list">{Object.entries(result.answers).map(([id, answer]) => <section className="playground-answer" key={id}><h3>{id}</h3><pre>{JSON.stringify(answer, null, 2)}</pre></section>)}</div><details className="playground-full-response"><summary>{t("playgroundFullResponse")}</summary><pre>{JSON.stringify(result, null, 2)}</pre></details></> : <div className="playground-output-empty"><Send size={22} strokeWidth={1.5} aria-hidden="true" /><p>{t(busy ? "runningInference" : "noResult")}</p></div>}
      </aside>
    </div>
  </>
}
