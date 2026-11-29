import { useState } from "react";

const HERO_IMAGE =
  "https://coresg-normal.trae.ai/api/ide/v1/text_to_image?prompt=sunlit%20green%20meadow%20with%20fresh%20leaves%20and%20soft%20yellow%20wildflowers%2C%20bright%20natural%20daylight%2C%20serene%20lush%20nature%20background%2C%20photographic&image_size=landscape_16_9";

const SAMPLES = {
  "Spam example": "Congratulations! You have won a free prize, call now to claim",
  "Ham example": "Hey, are we still meeting today?",
};

function LeafIcon({ className }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
      <path
        d="M20 4C10 4 4 10 4 18c0 1 0 2 0 2s1 0 2 0c8 0 14-6 14-16Z"
        fill="currentColor"
      />
      <path
        d="M5 19C9 15 12 12 18 10"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
        fill="none"
        opacity="0.7"
      />
    </svg>
  );
}

function SunIcon({ className }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
      <circle cx="12" cy="12" r="5" fill="currentColor" />
      <g stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
        <path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5M17.5 17.5L19 19M19 5l-1.5 1.5M6.5 17.5L5 19" />
      </g>
    </svg>
  );
}

function TokenBadge({ token, kind }) {
  const styles =
    kind === "spam" ? "bg-red-100 text-red-700" : "bg-emerald-100 text-emerald-700";
  return (
    <span
      className={`inline-block rounded-full px-3 py-1 text-sm font-semibold ${styles}`}
    >
      {token}
    </span>
  );
}

function TokenBadges({ tokens, kind }) {
  if (!tokens || tokens.length === 0) {
    return <p className="text-sm text-amber-900/50">None</p>;
  }
  return (
    <div className="flex flex-wrap gap-2">
      {tokens.map(([token]) => (
        <TokenBadge key={token} token={token} kind={kind} />
      ))}
    </div>
  );
}

export default function App() {
  const [text, setText] = useState(SAMPLES["Spam example"]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handlePredict() {
    setError("");
    setResult(null);

    if (!text.trim()) {
      setError("Please enter a message to classify.");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(await response.json());
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const isSpam = result?.label === "spam";
  const spamPercent = result ? Math.round(result.spam_probability * 1000) / 10 : 0;

  return (
    <div className="relative min-h-screen overflow-hidden bg-gradient-to-b from-amber-50 via-yellow-50 to-emerald-50 text-amber-950">
      <div
        className="pointer-events-none absolute inset-0 overflow-hidden"
        aria-hidden="true"
      >
        <LeafIcon className="absolute -left-10 top-40 h-56 w-56 text-emerald-200/50" />
        <LeafIcon className="absolute right-6 top-24 h-32 w-32 text-amber-200/60 -scale-x-100" />
        <LeafIcon className="absolute bottom-10 left-1/4 h-40 w-40 text-emerald-200/40" />
        <SunIcon className="absolute right-16 top-10 h-24 w-24 text-amber-300/70" />
      </div>

      <div className="relative mx-auto max-w-3xl px-4 py-10">
        <header className="relative overflow-hidden rounded-3xl shadow-lg shadow-amber-100 ring-1 ring-amber-200/80">
          <img
            src={HERO_IMAGE}
            alt="Sunlit green meadow with leaves and yellow flowers"
            className="h-48 w-full bg-gradient-to-br from-emerald-400 via-lime-300 to-amber-300 object-cover sm:h-60"
          />
          <div className="absolute inset-0 bg-gradient-to-r from-amber-950/80 via-amber-900/45 to-transparent" />
          <div className="absolute inset-0 flex flex-col justify-center px-6 sm:px-8">
            <h1 className="text-3xl font-extrabold tracking-tight text-white drop-shadow sm:text-4xl">
              SMS Spam Classifier
            </h1>
          </div>
        </header>

        <div className="mt-6 rounded-3xl bg-white/80 p-6 shadow-lg shadow-amber-100 ring-1 ring-amber-200 backdrop-blur">
          <div className="flex items-center gap-2">
            <LeafIcon className="h-5 w-5 text-emerald-600" />
            <label htmlFor="message" className="text-sm font-semibold text-amber-900">
              Message
            </label>
          </div>

          <div className="mt-3 flex flex-wrap gap-2">
            {Object.entries(SAMPLES).map(([name, sample]) => (
              <button
                key={name}
                type="button"
                onClick={() => setText(sample)}
                className="rounded-full border border-amber-200 bg-amber-50 px-3 py-1 text-sm font-medium text-amber-800 transition hover:bg-amber-100"
              >
                {name}
              </button>
            ))}
          </div>

          <textarea
            id="message"
            value={text}
            onChange={(event) => setText(event.target.value)}
            rows={5}
            placeholder="Type or paste the SMS message"
            className="mt-3 w-full resize-none rounded-xl border border-amber-200 bg-white/90 p-3 text-base outline-none transition placeholder:text-amber-900/40 focus:border-amber-400 focus:ring-2 focus:ring-amber-200"
          />

          <button
            type="button"
            onClick={handlePredict}
            disabled={loading}
            className="mt-4 w-full rounded-xl bg-gradient-to-r from-amber-400 to-yellow-500 px-4 py-3 text-base font-bold text-amber-950 shadow-md transition hover:from-amber-500 hover:to-yellow-600 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? "Classifying..." : "Predict"}
          </button>
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-amber-300 bg-amber-100 px-4 py-3 text-sm font-medium text-amber-900">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-6 rounded-3xl bg-white/90 p-6 shadow-lg shadow-amber-100 ring-1 ring-amber-200 backdrop-blur">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <span
                className={`rounded-xl px-4 py-2 text-lg font-bold ${
                  isSpam ? "bg-red-100 text-red-700" : "bg-emerald-100 text-emerald-700"
                }`}
              >
                {isSpam ? "SPAM" : "HAM"}
              </span>
              <div className="text-right">
                <p className="text-xs uppercase tracking-wide text-amber-900/50">
                  Confidence
                </p>
                <p className="text-2xl font-extrabold text-amber-900">
                  {(result.confidence * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="mt-6">
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-amber-900/80">
                <span className="font-semibold">Spam probability</span>
                <span>
                  Spam: {spamPercent.toFixed(1)}% · Ham: {(100 - spamPercent).toFixed(1)}%
                </span>
              </div>
              <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-amber-100">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-500 to-red-500 transition-all"
                  style={{ width: `${spamPercent}%` }}
                />
              </div>
            </div>

            <div className="mt-6 rounded-xl bg-amber-50 p-4 ring-1 ring-amber-100">
              <p className="text-xs font-semibold uppercase tracking-wide text-amber-900/50">
                Cleaned text seen by the model
              </p>
              <p className="mt-1 break-words font-mono text-sm text-amber-900">
                {result.cleaned || "(empty after cleaning)"}
              </p>
            </div>

            <div className="mt-6 grid gap-6 sm:grid-cols-2">
              <div>
                <p className="mb-2 text-sm font-semibold text-amber-900">
                  Words pushing toward SPAM
                </p>
                <TokenBadges tokens={result.spam_tokens} kind="spam" />
              </div>
              <div>
                <p className="mb-2 text-sm font-semibold text-amber-900">
                  Words pushing toward HAM
                </p>
                <TokenBadges tokens={result.ham_tokens} kind="ham" />
              </div>
            </div>
          </div>
        )}

        <footer className="mt-8 flex items-center justify-center gap-2 text-sm text-emerald-700">
          <LeafIcon className="h-4 w-4" />
          <span>Grow clean inboxes · SMS spam detection</span>
          <LeafIcon className="h-4 w-4 -scale-x-100" />
        </footer>
      </div>
    </div>
  );
}
