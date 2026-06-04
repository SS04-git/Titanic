// App.jsx — Titanic Survival Predictor
// All UI components live here, clearly sectioned.
// Data & ML logic is in data.js. Styles in App.css.

import { useEffect, useRef, useState } from "react";
import { MODELS, FEATURE_IMPORTANCE, DATASET, predict } from "./data";
import "./App.css";

function AlgorithmSelector({ selected, onSelect }) {
  return (
    <section className="card">
      <h2 className="section-title">
        <i className="fa-solid fa-layer-group title-icon" aria-hidden="true" />
        I · SELECT ALGORITHM
      </h2>
      <div className="algo-grid">
        {Object.entries(MODELS).map(([key, m]) => (
          <button key={key} className={`algo-btn ${selected === key ? "active" : ""}`} onClick={() => onSelect(key)}>
            <span className="algo-icon"><i className={m.icon} aria-hidden="true" /></span>
            <strong className="algo-name">{m.label}</strong>
            <span className="algo-stats">Accuracy {(m.accuracy * 100).toFixed(1)}% · AUC {m.auc.toFixed(3)}</span>
            <p className="algo-desc">{m.desc}</p>
            <span className="algo-params">{m.params}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

function Hero({ splashDone }) {
  return (
    <section className={`hero ${splashDone ? "hero-ready" : "hero-splash"}`}>
      <div className="hero-kicker">Titanic survival analytics</div>
      <div className="hero-title">TITANIC SURVIVAL PREDICTOR</div>
      <div className="hero-loader" aria-live="polite">
        {splashDone ? (
          <span>READY</span>
        ) : (
          <>
            <span className="hero-dots"><span>.</span><span>.</span><span>.</span></span>
            <span>LOADING</span>
          </>
        )}
      </div>
      <div className="hero-copy">
        KNN · Logistic Regression · Random Forest
      </div>
      <div className="hero-stats">
        <div className="hero-stat">
          <span>{DATASET.total}</span>
          <small>PASSENGERS</small>
        </div>
        <div className="hero-stat">
          <span>{DATASET.survivedPct}%</span>
          <small>SURVIVED</small>
        </div>
        <div className="hero-stat">
          <span>3</span>
          <small>MODELS</small>
        </div>
      </div>
      {!splashDone && <div className="hero-splash-note">Please wait while the dashboard loads</div>}
    </section>
  );
}

const DEFAULTS = { pclass: "1", sex: "female", age: "28", sibsp: "0", parch: "0", fare: "50", embarked: "S" };

function PassengerForm({ onPredict, loading }) {
  const [form, setForm] = useState(DEFAULTS);
  const set = k => e => setForm(f => ({ ...f, [k]: e.target.value }));
  const familySize = +form.sibsp + +form.parch + 1;

  return (
    <section className="card">
      <h2 className="section-title">
        <i className="fa-solid fa-id-card title-icon" aria-hidden="true" />
        II · PASSENGER DETAILS
      </h2>
      <div className="form-grid">
        <div className="field">
          <label>Ticket Class</label>
          <select value={form.pclass} onChange={set("pclass")}>
            <option value="1">1st Class — Upper</option>
            <option value="2">2nd Class — Middle</option>
            <option value="3">3rd Class — Lower</option>
          </select>
        </div>

        <div className="field">
          <label>Sex</label>
          <select value={form.sex} onChange={set("sex")}>
            <option value="female">Female</option>
            <option value="male">Male</option>
          </select>
        </div>

        <div className="field">
          <label>Age <span className="hint">years</span></label>
          <input type="number" min="0" max="100" value={form.age} onChange={set("age")} />
        </div>

        <div className="field">
          <label>Fare Paid <span className="hint">£ 1912</span></label>
          <input type="number" min="0" max="600" step="0.5" value={form.fare} onChange={set("fare")} />
        </div>

        <div className="field">
          <label>Siblings / Spouses <span className="hint">aboard</span></label>
          <input type="number" min="0" max="8" value={form.sibsp} onChange={set("sibsp")} />
        </div>

        <div className="field">
          <label>Parents / Children <span className="hint">aboard</span></label>
          <input type="number" min="0" max="6" value={form.parch} onChange={set("parch")} />
        </div>

        <div className="field">
          <label>Port of Embarkation</label>
          <select value={form.embarked} onChange={set("embarked")}>
            <option value="C">Cherbourg, France</option>
            <option value="Q">Queenstown, Ireland</option>
            <option value="S">Southampton, England</option>
          </select>
        </div>

        <div className="field">
          <label>Family Size <span className="hint">auto</span></label>
          <input type="number" readOnly value={familySize} style={{ opacity: 0.5, cursor: "default" }} />
        </div>
      </div>

      <div className="form-summary">
        <i className="fa-solid fa-user summary-icon" aria-hidden="true" />
        {form.sex}, age {form.age} · Class {form.pclass} · Family of {familySize} · £{form.fare} fare · {form.embarked} port
      </div>

      <button className="btn-predict" style={{ color: "#edeced" }} onClick={() => onPredict(form)} disabled={loading}>
        <i className="fa-solid fa-bolt btn-icon" style={{ color: "#edeced" }} aria-hidden="true" />
        {loading ? "ANALYSING…" : "PREDICT SURVIVAL"}
      </button>
    </section>
  );
}

const CONF_COLORS = {
  "Very High": "#93c5fd",
  High: "#60a5fa",
  Moderate: "#3b82f6",
  Low: "#1d4ed8",
};

function PredictionResult({ result, modelKey }) {
  if (!result) return null;
  const { survived, survivalProb, confidence, confidenceRate, allProbs } = result;
  const cc = CONF_COLORS[confidence] || "#60a5fa";

  return (
    <section className="card result-card">
      <h2 className="section-title">
        <i className="fa-solid fa-square-poll-vertical title-icon" aria-hidden="true" />
        III · PREDICTION RESULT
      </h2>

      <div className={`verdict ${survived ? "survived" : "died"}`}>
        <span className="verdict-icon">
          <i className={survived ? "fa-solid fa-circle-check" : "fa-solid fa-circle-xmark"} aria-hidden="true" />
        </span>
        <div className="verdict-body">
          <div className="verdict-status">{survived ? "SURVIVED" : "DID NOT SURVIVE"}</div>
          <div className="verdict-model">via {MODELS[modelKey].label}</div>
        </div>
        <div className="verdict-conf" style={{ borderColor: cc, color: cc }}>
          <div className="conf-label">Confidence</div>
          <div className="conf-value">{confidence}</div>
          <div className="conf-rate">{(confidenceRate * 100).toFixed(1)}%</div>
        </div>
      </div>

      <div className="prob-split">
        <div className="prob-box survive">
          <div className="prob-pct">{(survivalProb * 100).toFixed(1)}%</div>
          <div className="prob-label">Survival Rate</div>
          <div className="prob-bar" style={{ width: `${survivalProb * 100}%`, background: "#60a5fa" }} />
        </div>
        <div className="prob-divider">vs</div>
        <div className="prob-box die">
          <div className="prob-pct">{((1 - survivalProb) * 100).toFixed(1)}%</div>
          <div className="prob-label">Death Rate</div>
          <div className="prob-bar" style={{ width: `${(1 - survivalProb) * 100}%`, background: "#1e293b" }} />
        </div>
      </div>

      <div className="all-models-title">
        <i className="fa-solid fa-chart-simple title-icon" aria-hidden="true" />
        ALL MODELS COMPARISON <span className="hint">— 50% line = survival threshold</span>
      </div>
      {Object.entries(allProbs).map(([key, prob]) => {
        const survives = prob >= 0.5;
        return (
          <div key={key} className={`prob-row ${key === modelKey ? "prob-row-active" : ""}`}>
            <span className="prob-row-name">{MODELS[key].short}</span>
            <div className="prob-track">
              <div className="prob-fill" style={{ width: `${prob * 100}%`, background: survives ? "#60a5fa" : "#1e293b" }} />
              <div className="prob-midline" />
            </div>
            <span className="prob-val" style={{ color: survives ? "#93c5fd" : "#94a3b8" }}>{(prob * 100).toFixed(0)}%</span>
            <span className="prob-verdict">{survives ? "✓ Survives" : "✕ Dies"}</span>
          </div>
        );
      })}

      <div className="insight">
        <i className="fa-solid fa-lightbulb insight-icon" aria-hidden="true" />
        {survived
          ? `${(survivalProb * 100).toFixed(0)}% survival probability. ${result.familySize === 1 ? "Travelling alone." : `Family of ${result.familySize}.`}`
          : "Low survival odds — male sex, 3rd class, and higher age are the strongest predictors against survival."}
      </div>
    </section>
  );
}

function ModelEvaluation({ modelKey }) {
  const [tab, setTab] = useState("metrics");
  const m = MODELS[modelKey];

  return (
    <section className="card">
      <h2 className="section-title">
        <i className="fa-solid fa-chart-column title-icon" aria-hidden="true" />
         MODEL EVALUATION — {m.label}
      </h2>
      <div className="eval-meta">
        Test: {DATASET.test} passengers · Train: {DATASET.train} · Total: {DATASET.total}
      </div>

      <div className="tabs">
        {[
          ["metrics", "Metrics"],
          ["matrix", "Confusion Matrix"],
        ].map(([key, label]) => (
          <button key={key} className={`tab ${tab === key ? "tab-active" : ""}`} onClick={() => setTab(key)}>
            <i
              className={`fa-solid ${key === "metrics" ? "fa-chart-simple" : "fa-table-cells-large"} tab-icon`}
              aria-hidden="true"
            />
            {label}
          </button>
        ))}
      </div>

      {tab === "metrics" && (
        <div className="metrics-grid">
          {[
            ["Accuracy", m.accuracy, "Overall correct predictions"],
            ["Precision", m.precision, "Of predicted survivors, % correct"],
            ["Recall", m.recall, "Of actual survivors, % found"],
            ["F1 Score", m.f1, "Harmonic mean of precision & recall"],
          ].map(([label, val, desc]) => (
            <div key={label} className={`metric-card ${label === "Accuracy" ? "metric-highlight" : ""}`}>
              <div className="metric-val">{(val * 100).toFixed(1)}%</div>
              <div className="metric-label">{label}</div>
              <div className="metric-desc">{desc}</div>
            </div>
          ))}
        </div>
      )}

      {tab === "matrix" && (
        <div>
          <div className="cm-grid">
            {[
              { val: m.cm[1][1], label: "True Positive", sub: "Correctly predicted survived", c: "#061bb0", bg: "#ffffff" },
              { val: m.cm[0][1], label: "False Positive", sub: "Predicted survived, actually died", c: "#1237ff", bg: "#f8f8f9" },
              { val: m.cm[1][0], label: "False Negative", sub: "Predicted died, actually survived", c: "#3b82f6", bg: "#ffffff" },
              { val: m.cm[0][0], label: "True Negative", sub: "Correctly predicted died", c: "#1d4ed8", bg: "#f8f8f9" },
            ].map(cell => (
              <div key={cell.label} className="cm-cell" style={{ background: cell.bg, borderColor: cell.c }}>
                <div className="cm-num" style={{ color: cell.c }}>{cell.val}</div>
                <div className="cm-label">{cell.label}</div>
                <div className="cm-sub">{cell.sub}</div>
              </div>
            ))}
          </div>
          <div className="cm-footer">
            Predicted Survived: {m.cm[1][1] + m.cm[0][1]} &nbsp;·&nbsp; Predicted Died: {m.cm[1][0] + m.cm[0][0]} &nbsp;·&nbsp;
            Actual Survivors: {m.cm[1][1] + m.cm[1][0]} &nbsp;·&nbsp; Actual Deaths: {m.cm[0][0] + m.cm[0][1]}
          </div>
        </div>
      )}
    </section>
  );
}

function FeatureImportance() {
  const max = FEATURE_IMPORTANCE[0].value;

  return (
    <section className="card">
      <h2 className="section-title">
        <i className="fa-solid fa-ranking-star title-icon" aria-hidden="true" />
        IV · FEATURE IMPORTANCE <span className="hint">— Random Forest</span>
      </h2>
      <div className="fi-list">
        {FEATURE_IMPORTANCE.map((f, i) => (
          <div key={f.name} className="fi-row">
            <span className="fi-name">{f.name}</span>
            <div className="fi-track">
              <div
                className="fi-bar"
                style={{
                  width: `${(f.value / max) * 100}%`,
                  background: i === 0 ? "#93c5fd" : `rgba(96,165,250,${0.35 + f.value * 3.5})`,
                }}
              />
            </div>
            <span className="fi-pct">{(f.value * 100).toFixed(1)}%</span>
            <span className="fi-desc">{f.desc}</span>
          </div>
        ))}
      </div>
      <p className="fi-note">
        <strong>Sex</strong> at 81.6% reflects the "women and children first" evacuation rule.
        <strong> Fare</strong> and <strong>Age</strong> are distant second and third.
      </p>
    </section>
  );
}

export default function App() {
  const [model, setModel] = useState("random_forest");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [lastForm, setLastForm] = useState(null);
  const [splashDone, setSplashDone] = useState(false);
  const mainRef = useRef(null);

  function handlePredict(form) {
    setLastForm(form);
    setLoading(true);
    setTimeout(() => {
      setResult(predict(form, model));
      setLoading(false);
      document.getElementById("result-anchor")?.scrollIntoView({ behavior: "smooth" });
    }, 500);
  }

  useEffect(() => {
    if (lastForm && result) {
      setResult(predict(lastForm, model));
    }
  }, [model]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setSplashDone(true);
      mainRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 1800);

    return () => window.clearTimeout(timer);
  }, []);

  return (
    <div className="app">
      <main className="app-main" ref={mainRef}>
        <Hero splashDone={splashDone} />
        <AlgorithmSelector selected={model} onSelect={setModel} />
        <PassengerForm onPredict={handlePredict} loading={loading} />
        <div id="result-anchor" />
        {result && <PredictionResult result={result} modelKey={model} />}
        <ModelEvaluation modelKey={model} />
        <FeatureImportance />
      </main>

      <footer className="app-footer">
        <i className="fa-solid fa-code footer-icon" aria-hidden="true" />
        Python: preprocess.py · knn_model.py · logistic_model.py · random_forest_model.py · train.py
      </footer>
    </div>
  );
}
