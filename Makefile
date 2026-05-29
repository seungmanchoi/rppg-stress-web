.PHONY: dev backend frontend test clean install

install:
	cd backend && uv sync
	cd frontend && npm install

backend:
	cd backend && uv run uvicorn app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

dev:
	@trap 'kill 0' INT; \
	 make backend & make frontend & wait

test:
	cd backend && uv run pytest -q
	cd frontend && npm test -- --run

clean:
	rm -rf backend/.pytest_cache backend/.ruff_cache
	rm -rf frontend/dist frontend/node_modules
