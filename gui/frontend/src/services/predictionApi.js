const endpoint = import.meta.env.DEV
  ? "/api/predict"
  : "/zomato-api/api/predict";

export async function predictDelivery(requestData) {
  const response = await fetch(endpoint, {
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
        : data.detail?.map?.(issue => issue.msg).join(", ") ||
          "Something went wrong while predicting delivery time."
    );
  }

  return data;
}