"""Run the dev server on the configured port: python -m src.api"""

import uvicorn

from src.config import settings

if __name__ == "__main__":
    uvicorn.run("src.api.main:app", port=settings.api_port, reload=True)
