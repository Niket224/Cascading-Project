from fastapi import FastAPI

app = FastAPI(title="hybrid-agent-framework")


@app.get("/")
def read_root() -> dict[str, str]:
    return {"service": "hybrid-agent-framework", "status": "ok"}


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "healthy", "service": "hybrid-agent-framework"}
