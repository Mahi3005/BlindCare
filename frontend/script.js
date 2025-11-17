document.getElementById("strokeForm").addEventListener("submit", async function(e) {
    e.preventDefault();

    const formData = new FormData(e.target);
    let patientData = {};

    formData.forEach((value, key) => {
        patientData[key] = value;
    });

    // Convert numeric values
    patientData.age = parseFloat(patientData.age);
    patientData.avg_glucose_level = parseFloat(patientData.avg_glucose_level);
    patientData.bmi = parseFloat(patientData.bmi);
    patientData.hypertension = parseInt(patientData.hypertension);
    patientData.heart_disease = parseInt(patientData.heart_disease);

    // Send to FastAPI Backend
    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(patientData)
        });

        const result = await response.json();
        const box = document.getElementById("resultBox");

        box.classList.remove("hidden");

        if (result.prediction === 1) {
            box.classList.add("danger");
            box.classList.remove("success");
            box.innerHTML = `<h3>⚠ High Stroke Risk</h3><p>Probability: ${(result.stroke_probability * 100).toFixed(2)}%</p>`;
        } else {
            box.classList.add("success");
            box.classList.remove("danger");
            box.innerHTML = `<h3>✔ Low Stroke Risk</h3><p>Probability: ${(result.stroke_probability * 100).toFixed(2)}%</p>`;
        }

    } catch (error) {
        alert("Error connecting to API. Make sure FastAPI is running.");
        console.error(error);
    }
});
