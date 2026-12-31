"""Live smoke test against a running API and the bundled sample PDF."""
import argparse
from pathlib import Path
from uuid import uuid4

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    pdf_path = Path(__file__).resolve().parent / "sample.pdf"
    password = "DemoStrongPassword123!"
    with httpx.Client(base_url=args.base_url, timeout=180) as client:
        client.get("/health").raise_for_status()
        users = []
        for _ in range(2):
            email = f"smoke-{uuid4().hex[:10]}@example.com"
            response = client.post("/auth/register", json={"email": email, "password": password})
            response.raise_for_status()
            response = client.post("/auth/login", json={"email": email, "password": password})
            response.raise_for_status()
            users.append({"Authorization": "Bearer " + response.json()["access_token"]})
        a, b = users
        response = client.post("/documents/upload", headers=a,
                               files={"file": ("sample.pdf", pdf_path.read_bytes(), "application/pdf")})
        response.raise_for_status()
        document = response.json()
        assert document["status"] == "ready" and document["total_pages"] == 4
        doc_id = document["doc_id"]
        try:
            for question, language in [
                ("How long do customers have to request a refund?", "en"),
                ("रिफंड का अनुरोध कितने दिनों में किया जा सकता है?", "hi"),
            ]:
                response = client.post("/chat/ask", headers=a, json={"question": question, "doc_id": doc_id})
                response.raise_for_status()
                answer = response.json()
                assert answer["found_evidence"] and answer["language"] == language, answer
                assert any(c["page_number"] == 2 for c in answer["citations"]), answer
                print(f"{language}: {answer['answer']}")
            response = client.post("/chat/ask", headers=a, json={"question": "What is the capital of Brazil?"})
            response.raise_for_status()
            assert not response.json()["found_evidence"]
            assert response.json()["citations"] == []
            assert client.get(f"/documents/{doc_id}", headers=b).status_code == 404
            assert client.delete(f"/documents/{doc_id}", headers=b).status_code == 404
            assert client.post("/chat/ask", headers=b, json={"question": "refund", "doc_id": doc_id}).status_code == 404
            response = client.post("/chat/ask", headers=b, json={"question": "refund"})
            response.raise_for_status()
            assert not response.json()["found_evidence"]
            print("PASS: English, Hindi, page references, abstention and cross-user isolation")
        finally:
            client.delete(f"/documents/{doc_id}", headers=a).raise_for_status()


if __name__ == "__main__":
    main()
