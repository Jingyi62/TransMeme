# Security

Do not commit API keys, bearer tokens, cookies, signed URLs, or `.env` files.
Use the environment variables in `.env.example`.

The annotation UI binds to localhost by default. Use an authenticated HTTPS
proxy if it must be exposed to other users.
