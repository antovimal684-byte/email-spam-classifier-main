async function predictSpam() {

    const message = document.getElementById("message").value;

    const loading = document.getElementById("loading");

    const resultCard = document.getElementById("result-card");

    loading.style.display = "block";

    resultCard.style.display = "none";

    const formData = new FormData();

    formData.append("message", message);

    const response = await fetch("/predict", {
        method: "POST",
        body: formData
    });

    const data = await response.json();

    loading.style.display = "none";

    resultCard.style.display = "block";

    document.getElementById("prediction").innerText =
        data.prediction;

    document.getElementById("confidence").innerText =
        "Confidence: " + data.confidence + "%";

    if(data.prediction === "Spam"){
        document.getElementById("prediction").style.color =
        "#ff4d6d";
    }
    else{
        document.getElementById("prediction").style.color =
        "#00ff99";
    }

}