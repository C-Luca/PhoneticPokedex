"""Convenience launcher for The Phonetic Pokédex web application."""

from __future__ import annotations

import uvicorn


def main() -> None:
    print("Starting The Phonetic Pokédex at http://127.0.0.1:8000 ...")
    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
