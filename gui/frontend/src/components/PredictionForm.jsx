
import { useState } from "react";
import FormSection from "./FormSection";
import { predictDelivery } from "../services/predictionApi";

const initialForm = {
  Delivery_person_Age: "30",
  Delivery_person_Ratings: "4.6",
  Vehicle_condition: "2",
  multiple_deliveries: "1",
  Restaurant_latitude: "12.9352",
  Restaurant_longitude: "77.6245",
  Delivery_location_latitude: "12.9752",
  Delivery_location_longitude: "77.6845",
  Order_Date: "2022-02-15",
  Time_Orderd: "18:30",
  Weather_conditions: "Sunny",
  Road_traffic_density: "High",
  Type_of_order: "Meal",
  Type_of_vehicle: "motorcycle",
  Festival: "No",
  City: "Metropolitian",
};

const categories = {
  Weather_conditions: [
    "Cloudy",
    "Fog",
    "Sandstorms",
    "Stormy",
    "Sunny",
    "Windy",
  ],
  Road_traffic_density: ["High", "Jam", "Low", "Medium"],
  Type_of_order: ["Buffet", "Drinks", "Meal", "Snack"],
  Type_of_vehicle: [
    "bicycle",
    "electric_scooter",
    "motorcycle",
    "scooter",
  ],
  Festival: ["No", "Yes"],
  City: ["Metropolitian", "Semi-Urban", "Urban"],
};

function InputField({
  label,
  name,
  value,
  onChange,
  type = "text",
  options,
  min,
  max,
  step,
}) {
  const commonClass =
    "w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-sm text-slate-700 outline-none transition focus:border-blue-500 focus:ring-2 focus:ring-blue-100";

  return (
    <div>
      <label
        htmlFor={name}
        className="mb-2 block text-sm font-medium text-slate-700"
      >
        {label}
      </label>

      {options ? (
        <select
          id={name}
          name={name}
          value={value}
          onChange={onChange}
          className={commonClass}
          required
        >
          {options.map((option) => (
            <option key={option} value={option}>
              {option}
            </option>
          ))}
        </select>
      ) : (
        <input
          id={name}
          name={name}
          type={type}
          value={value}
          onChange={onChange}
          className={commonClass}
          required
          min={min}
          max={max}
          step={step ?? (type === "number" ? "any" : undefined)}
        />
      )}
    </div>
  );
}

function PredictionForm() {
  const [form, setForm] = useState(initialForm);
  const [model, setModel] = useState("knn");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function handleChange(event) {
    const { name, value } = event.target;

    setForm((previous) => ({
      ...previous,
      [name]: value,
    }));
  }

  function handleReset() {
    setForm(initialForm);
    setModel("knn");
    setResult(null);
    setError("");
  }

  async function handleSubmit(event) {
    event.preventDefault();

    setLoading(true);
    setResult(null);
    setError("");

    try {
      const order = {
        ...form,
        Delivery_person_Age: Number(form.Delivery_person_Age),
        Delivery_person_Ratings: Number(form.Delivery_person_Ratings),
        Vehicle_condition: Number(form.Vehicle_condition),
        multiple_deliveries: Number(form.multiple_deliveries),
        Restaurant_latitude: Number(form.Restaurant_latitude),
        Restaurant_longitude: Number(form.Restaurant_longitude),
        Delivery_location_latitude: Number(
          form.Delivery_location_latitude
        ),
        Delivery_location_longitude: Number(
          form.Delivery_location_longitude
        ),
        Order_Date: form.Order_Date.split("-").reverse().join("-"),
      };

      const data = await predictDelivery({ model, order });
      setResult(data);
    } catch (err) {
      setError(err.message || "Unable to get a prediction.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <FormSection
        title="Delivery Person & Vehicle"
        description="Enter the delivery person's information."
      >
        <InputField
          label="Delivery Person Age"
          name="Delivery_person_Age"
          type="number"
          min={18}
          max={45}
          step={1}
          value={form.Delivery_person_Age}
          onChange={handleChange}
        />

        <InputField
          label="Delivery Person Rating"
          name="Delivery_person_Ratings"
          type="number"
          min={1}
          max={5}
          step={0.1}
          value={form.Delivery_person_Ratings}
          onChange={handleChange}
        />

        <InputField
          label="Vehicle Condition (0–2)"
          name="Vehicle_condition"
          type="number"
          min={0}
          max={2}
          step={1}
          value={form.Vehicle_condition}
          onChange={handleChange}
        />

        <InputField
          label="Multiple Deliveries (0–3)"
          name="multiple_deliveries"
          type="number"
          min={0}
          max={3}
          step={1}
          value={form.multiple_deliveries}
          onChange={handleChange}
        />
      </FormSection>

      <FormSection
        title="Restaurant & Delivery Location"
        description="Enter the geographical coordinates."
      >
        <InputField
          label="Restaurant Latitude"
          name="Restaurant_latitude"
          type="number"
          min={-90}
          max={90}
          value={form.Restaurant_latitude}
          onChange={handleChange}
        />

        <InputField
          label="Restaurant Longitude"
          name="Restaurant_longitude"
          type="number"
          min={-180}
          max={180}
          value={form.Restaurant_longitude}
          onChange={handleChange}
        />

        <InputField
          label="Delivery Latitude"
          name="Delivery_location_latitude"
          type="number"
          min={-90}
          max={90}
          value={form.Delivery_location_latitude}
          onChange={handleChange}
        />

        <InputField
          label="Delivery Longitude"
          name="Delivery_location_longitude"
          type="number"
          min={-180}
          max={180}
          value={form.Delivery_location_longitude}
          onChange={handleChange}
        />
      </FormSection>

      <FormSection
        title="Order Date & Time"
        description="When was the order placed?"
      >
        <InputField
          label="Order Date"
          name="Order_Date"
          type="date"
          value={form.Order_Date}
          onChange={handleChange}
        />

        <InputField
          label="Order Time"
          name="Time_Orderd"
          type="time"
          value={form.Time_Orderd}
          onChange={handleChange}
        />
      </FormSection>

      <FormSection
        title="Order Conditions"
        description="Select the conditions related to this delivery."
      >
        <InputField
          label="Weather Conditions"
          name="Weather_conditions"
          value={form.Weather_conditions}
          onChange={handleChange}
          options={categories.Weather_conditions}
        />

        <InputField
          label="Road Traffic Density"
          name="Road_traffic_density"
          value={form.Road_traffic_density}
          onChange={handleChange}
          options={categories.Road_traffic_density}
        />

        <InputField
          label="Type of Order"
          name="Type_of_order"
          value={form.Type_of_order}
          onChange={handleChange}
          options={categories.Type_of_order}
        />

        <InputField
          label="Type of Vehicle"
          name="Type_of_vehicle"
          value={form.Type_of_vehicle}
          onChange={handleChange}
          options={categories.Type_of_vehicle}
        />

        <InputField
          label="Festival"
          name="Festival"
          value={form.Festival}
          onChange={handleChange}
          options={categories.Festival}
        />

        <InputField
          label="City"
          name="City"
          value={form.City}
          onChange={handleChange}
          options={categories.City}
        />
      </FormSection>

      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="mb-4 text-lg font-semibold text-slate-800">
          Choose Prediction Model
        </h2>

        <select
          value={model}
          onChange={(event) => setModel(event.target.value)}
          className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2.5 text-sm"
        >
          <option value="knn">KNN Regressor</option>
          <option value="linear_regression">Linear Regression</option>
        </select>

        <div className="mt-5 grid grid-cols-1 gap-3 sm:grid-cols-2">
          <button
            type="submit"
            disabled={loading}
            className="rounded-lg bg-blue-600 px-5 py-3 font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-60"
          >
            {loading ? "Predicting..." : "Predict Delivery Time"}
          </button>

          <button
            type="button"
            onClick={handleReset}
            disabled={loading}
            className="rounded-lg border border-slate-300 bg-white px-5 py-3 font-semibold text-slate-700 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-60"
          >
            Reset Form
          </button>
        </div>

        {error && (
          <p className="mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-700">
            {error}
          </p>
        )}

        {result && (
          <div className="mt-5 rounded-xl bg-blue-50 p-5 text-center">
            <p className="text-sm font-medium text-blue-700">
              {result.model}
            </p>

            <p className="mt-2 text-4xl font-bold text-blue-900">
              {result.predicted_delivery_time}
            </p>

            <p className="mt-1 text-sm text-blue-700">
              minutes predicted delivery time
            </p>
          </div>
        )}
      </section>
    </form>
  );
}

export default PredictionForm;
