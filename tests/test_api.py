
import pandas as pd
import numpy as np

from pathlib import Path
from fastapi.testclient import TestClient

from app.api import app


ROOT = Path(__file__).resolve().parents[1]


def main():

    print("\n========== PREDICTAI API TESTING ==========")

    data = pd.read_csv(
        ROOT / "data" / "processed" /
        "FD001_test.csv"
    )

    sample = data[
        data["engine_id"] == 1
    ].copy()

    observations = sample.to_dict(
        orient="records"
    )

    with TestClient(app) as client:

        # 1. Root endpoint
        response = client.get("/")

        assert response.status_code == 200

        print("Root endpoint: PASS")

        # 2. Health endpoint
        response = client.get("/health")

        assert response.status_code == 200

        assert response.json()["model_loaded"]

        assert response.json()[
            "ensemble_members"
        ] == 3

        print("Health endpoint: PASS")

        # 3. Input schema
        response = client.get("/schema")

        assert response.status_code == 200

        required = response.json()[
            "required_columns"
        ]

        assert len(required) == 19

        print("Input schema: PASS")

        # 4. Latest prediction
        response = client.post(
            "/predict",
            json={
                "observations": observations,
                "latest_only": True
            }
        )

        assert response.status_code == 200

        result = response.json()

        assert result["returned_predictions"] == 1

        latest = result["predictions"][0]

        assert latest["Predicted_RUL"] >= 0

        assert (
            0 <= latest["Failure_Probability"] <= 1
        )

        print("Latest prediction: PASS")

        # 5. Full trajectory prediction
        response = client.post(
            "/predict",
            json={
                "observations": observations,
                "latest_only": False
            }
        )

        assert response.status_code == 200

        assert response.json()[
            "returned_predictions"
        ] == len(sample)

        full = response.json()["predictions"]

        print("Full trajectory prediction: PASS")

        # 6. Consistency with direct inference
        predictor = client.app.state.predictor

        direct = predictor.predict(sample)

        np.testing.assert_allclose(
            [row["Predicted_RUL"] for row in full],
            direct["Predicted_RUL"].to_numpy(),
            rtol=1e-5,
            atol=2e-4
        )

        print("API inference parity: PASS")

        # 7. Missing required feature
        invalid = [
            row.copy() for row in observations
        ]

        invalid[0].pop("sensor_11")

        response = client.post(
            "/predict",
            json={
                "observations": invalid
            }
        )

        assert response.status_code == 422

        print("Missing feature validation: PASS")

        # 8. Duplicate operating cycle
        invalid = observations + [
            observations[0].copy()
        ]

        response = client.post(
            "/predict",
            json={
                "observations": invalid
            }
        )

        assert response.status_code == 422

        print("Duplicate cycle validation: PASS")

        # 9. Non-consecutive operating cycles
        invalid = (
            observations[:2] + observations[3:]
        )

        response = client.post(
            "/predict",
            json={
                "observations": invalid
            }
        )

        assert response.status_code == 422

        print("Non-consecutive cycle validation: PASS")

        # 10. Empty input
        response = client.post(
            "/predict",
            json={"observations": []}
        )

        assert response.status_code == 422

        print("Empty input validation: PASS")

        # 11. Non-numeric sensor value
        invalid = [
            row.copy() for row in observations
        ]

        invalid[0]["sensor_11"] = "invalid"

        response = client.post(
            "/predict",
            json={
                "observations": invalid
            }
        )

        assert response.status_code == 422

        print("Non-numeric sensor validation: PASS")

        # 12. API documentation
        response = client.get("/docs")

        assert response.status_code == 200

        response = client.get("/openapi.json")

        assert response.status_code == 200

        print("API documentation: PASS")

        print("\n========== SAMPLE API RESPONSE ==========")

        for key, value in latest.items():

            print(f"{key}: {value}")

    print("\n========== ALL 12 API TESTS PASSED ==========")


if __name__ == "__main__":

    main()
