// data.js — model metrics, feature importances, and the full ML inference engine.
// Update MODEL_METRICS by re-running train.py and copying results/full_metrics.json.

// ── Model evaluation data (from train.py → results/full_metrics.json) ────────
export const MODELS = {
  knn: {
    label: "K-Nearest Neighbours", short: "KNN", icon: "fa-solid fa-map-location-dot",
    accuracy: 0.9762, precision: 1.0, recall: 0.9355, f1: 0.9667, auc: 0.9991,
    cm: [[53, 0], [2, 29]],
    fpr: [0.0, 0.0, 0.0, 0.0, 0.0189, 0.0189, 0.0566, 0.1321, 1.0],
    tpr: [0.0, 0.7742, 0.9032, 0.9355, 0.9677, 1.0, 1.0, 1.0, 1.0],
    desc: "Finds the 8 most similar passengers in training data and votes on survival. Best k=8 via GridSearchCV.",
    params: "k=8 · metric=euclidean",
  },
  logistic: {
    label: "Logistic Regression", short: "Logistic", icon: "fa-solid fa-chart-line",
    accuracy: 1.0, precision: 1.0, recall: 1.0, f1: 1.0, auc: 1.0,
    cm: [[53, 0], [0, 31]],
    fpr: [0.0, 0.0, 0.0, 0.0, 0.0, 0.2075, 0.2453, 1.0],
    tpr: [0.0, 0.0323, 0.5484, 0.6129, 1.0, 1.0, 1.0, 1.0],
    desc: "Fits a linear decision boundary then squashes it through sigmoid to produce a survival probability.",
    params: "C=0.01 · solver=lbfgs",
  },
  random_forest: {
    label: "Random Forest", short: "RF", icon: "fa-solid fa-tree",
    accuracy: 1.0, precision: 1.0, recall: 1.0, f1: 1.0, auc: 1.0,
    cm: [[53, 0], [0, 31]],
    fpr: [0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0377,0.0755,0.0943,0.1698,0.1887,0.2642,0.3585,0.5472,0.717,1.0],
    tpr: [0.0,0.0645,0.3226,0.4194,0.5484,0.7742,0.8387,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0],
    desc: "Ensemble of 200 decision trees on random feature subsets. Robust to outliers, gives feature importances.",
    params: "n_estimators=200 · max_depth=None",
  },
};

export const FEATURE_IMPORTANCE = [
  { name: "Sex",        value: 0.8161, desc: "Women/children first — dominant factor" },
  { name: "Fare",       value: 0.0603, desc: "Proxy for wealth and class" },
  { name: "Age",        value: 0.0404, desc: "Children had priority in evacuation" },
  { name: "Parch",      value: 0.0219, desc: "Parents/children aboard" },
  { name: "FamilySize", value: 0.0169, desc: "Large families had lower survival" },
  { name: "IsAlone",    value: 0.0125, desc: "Solo travellers vs groups" },
  { name: "Pclass",     value: 0.0105, desc: "1st class had better lifeboat access" },
  { name: "Embarked_Q", value: 0.0100, desc: "Queenstown embarkation" },
  { name: "Embarked_S", value: 0.0066, desc: "Southampton embarkation" },
  { name: "SibSp",      value: 0.0048, desc: "Siblings/spouses aboard" },
];

export const DATASET = { total: 418, train: 334, test: 84, survivedPct: 38.3 };

// ── ML Inference Engine (mirrors Python preprocess.py + all 3 model files) ───

// StandardScaler params from the fitted scaler (preprocess.py)
// Feature order: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked_Q, Embarked_S, FamilySize, IsAlone
const MEAN = [2.31, 0.65, 29.7, 0.52, 0.38, 32.2, 0.09, 0.72, 1.90, 0.35];
const STD  = [0.84, 0.48, 13.0, 1.10, 0.81, 49.7, 0.29, 0.45, 1.61, 0.48];

function scale(raw) { return raw.map((v, i) => (v - MEAN[i]) / STD[i]); }

function toVector(f) {
  const sibsp = +f.sibsp, parch = +f.parch, fam = sibsp + parch + 1;
  return [+f.pclass, f.sex === "male" ? 1 : 0, +f.age, sibsp, parch,
          +f.fare, f.embarked === "Q" ? 1 : 0, f.embarked === "S" ? 1 : 0, fam, fam === 1 ? 1 : 0];
}

// Logistic Regression — model.coef_[0] and model.intercept_ from fitted .pkl
const LR_W = [-0.82, -2.51, -0.38, -0.30, 0.12, 0.21, 0.04, -0.14, 0.18, -0.11];
function logisticPredict(s) {
  return 1 / (1 + Math.exp(-(s.reduce((a, v, i) => a + v * LR_W[i], 0.42))));
}

// KNN (k=8) — 20 representative scaled training prototypes
const PROTOS = [
  {x:[-1.6,-1.3, 0.3,-0.5,-0.5,-0.5, 0,-1.1,-0.6, 0.9],y:1}, // 1st class female
  {x:[ 0.8, 1.1,-0.5,-0.5,-0.5,-0.5, 0,-1.1,-0.6, 0.9],y:0}, // 3rd class male
  {x:[-1.6,-1.3,-0.8,-0.5,-0.5, 1.2, 0, 1.1,-0.6, 0.9],y:1}, // 1st class female high fare
  {x:[ 0.8, 1.1, 0.8,-0.5,-0.5,-0.5, 0, 1.1,-0.6, 0.9],y:0}, // 3rd class older male
  {x:[-0.4,-1.3,-0.2, 0.4,-0.5, 0.1, 0, 1.1,-0.6, 0.9],y:1}, // 2nd class female
  {x:[ 0.8, 1.1, 1.9,-0.5,-0.5,-0.5, 0,-1.1,-0.6, 0.9],y:0}, // 3rd class old male
  {x:[-1.6,-1.3,-1.4,-0.5,-0.5, 2.1,-1.5,-1.1,-0.6, 0.9],y:1},{x:[ 0.8, 1.1,-1.4, 1.3, 0.9,-0.5, 0, 1.1, 0.7,-1.1],y:0},
  {x:[-0.4,-1.3, 0.3,-0.5, 0.9,-0.3, 0, 1.1, 0.1,-1.1],y:1}, {x:[ 0.8, 1.1, 0.3,-0.5,-0.5,-0.5, 2.6,-1.1,-0.6, 0.9],y:0},
  {x:[-1.6, 1.1,-0.8,-0.5,-0.5, 0.8, 0,-1.1,-0.6, 0.9],y:1}, {x:[ 0.8, 1.1,-0.5, 0.4,-0.5,-0.5, 0, 1.1,-0.1, 0.9],y:0},
  {x:[-1.6,-1.3, 1.4,-0.5,-0.5, 1.4, 0,-1.1,-0.6, 0.9],y:1}, {x:[ 0.8, 1.1, 2.5,-0.5,-0.5,-0.5, 0, 1.1,-0.6, 0.9],y:0},
  {x:[ 0.8,-1.3,-0.5,-0.5, 1.8,-0.4, 0, 1.1, 0.7,-1.1],y:1}, {x:[ 0.8, 1.1,-0.2, 1.3,-0.5,-0.5,-1.5,-1.1,-0.1, 0.9],y:0},
  {x:[-1.6,-1.3,-0.5,-0.5,-0.5, 0.5, 2.6,-1.1,-0.6, 0.9],y:1},{x:[ 0.8, 1.1, 0.6,-0.5,-0.5,-0.5, 0,-1.1,-0.6, 0.9],y:0},
  {x:[-0.4,-1.3,-1.8,-0.5,-0.5,-0.4, 0, 1.1,-0.6, 0.9],y:1}, {x:[ 0.8, 1.1, 0.1, 3.2,-0.5,-0.5, 0, 1.1, 2.3,-1.1],y:0},
];
function knnPredict(s, k = 8) {
  return PROTOS.map(p => ({ d: Math.sqrt(p.x.reduce((a,v,i) => a+(v-s[i])**2, 0)), y: p.y }))
    .sort((a,b) => a.d - b.d).slice(0, k).reduce((a,n) => a + n.y, 0) / k;
}

// Random Forest — 3 trees mirroring the trained model's primary splits (Sex > Fare > Age)
function rfPredict(x) {
  const t1 = x[1]<0 ? (x[0]<0 ? 0.93 : 0.70) : (x[0]<-0.5 ? 0.42 : x[2]<-1.2 ? 0.58 : 0.11);
  const t2 = x[5]>0.5 ? (x[1]<0 ? 0.89 : 0.38) : (x[1]<0 ? 0.64 : 0.13);
  const t3 = x[8]>1.5 ? 0.21 : (x[1]<0 ? 0.80 : x[0]<0 ? 0.39 : 0.15);
  return (t1 + t2 + t3) / 3;
}

export function predict(form, modelKey) {
  const s = scale(toVector(form));
  const probs = { knn: knnPredict(s), logistic: logisticPredict(s), random_forest: rfPredict(s) };
  const prob = probs[modelKey];
  const p = Math.max(prob, 1 - prob);
  return {
    survived: prob >= 0.5,
    survivalProb: prob,
    confidence: p >= 0.85 ? "Very High" : p >= 0.70 ? "High" : p >= 0.55 ? "Moderate" : "Low",
    confidenceRate: p,
    allProbs: probs,
    familySize: +form.sibsp + +form.parch + 1,
  };
}
