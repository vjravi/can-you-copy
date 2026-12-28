# Browser tests

```bash
cd tests/e2e
npm ci
npx playwright install --with-deps chromium   # or set CYC_CHROME to a Chrome binary
npm test                          # against the built-in mock API
CYC_URL=http://localhost:8000 npm test   # against a running app started with CYC_FAKE_MODELS=1
```

Set `CYC_SHOTS=<folder>` to save screenshots.
