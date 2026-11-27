
const API_BASE_URL = "http://127.0.0.1:8000";

export async function predictDelivery(requestData) {
  const response = await fetch(`${API_BASE_URL}/api/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(requestData),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : "Something went wrong while predicting delivery time."
    );
  }

  return data;
}
