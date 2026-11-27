
import PredictionForm from "./components/PredictionForm";

function App() {
  return (
    <div className="min-h-screen bg-slate-50">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-5">
          <div>
            <h1 className="text-2xl font-bold text-slate-900">
              Zomato<span className="text-orange-500">Predict</span>
            </h1>
            <p className="mt-1 text-sm text-slate-500">
              AI-powered food delivery time prediction
            </p>
          </div>

          <span className="rounded-full bg-green-50 px-3 py-1.5 text-xs font-medium text-green-700">
            Prediction System
          </span>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-6xl px-6 py-10">
        <div className="mb-8">
          <h2 className="text-3xl font-bold text-slate-900">
            Predict Your Delivery Time
          </h2>

          <p className="mt-3 max-w-2xl text-slate-600">
            Enter the order details below, choose a machine learning model,
            and get an estimated food delivery time in minutes.
          </p>
        </div>

        <PredictionForm />
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-5 text-center">
        <p className="text-sm text-slate-500">
          Machine Learning Project | Zomato Delivery Prediction
        </p>
      </footer>
    </div>
  );
}

export default App;
