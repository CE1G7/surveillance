# Reverse proxy (nginx)

The only public entry point. Deployed on its own and connects to the frontend
and the API by IP.

| Path | Goes to | Used by |
| --- | --- | --- |
| `/` | frontend | browser |
| `/api/` | API | browser (REST) |
| `/api/v1/events/stream` | API, unbuffered | browser (Server-Sent Events) |
| `/api/v1/auth/login` | API, rate limited (10/min per IP) | browser |
| `/api/v1/edge/` | API, 200 MB uploads streamed | edge device |
| `/ws` | API, WebSocket upgrade | browser |
| `/healthz` | the proxy itself | monitoring |

## Run

```
cp .env.example .env    # set FRONTEND_UPSTREAM and API_UPSTREAM
docker build -t proxy .
docker run -d --env-file .env -p 80:80 proxy
```

The upstreams are read at container start, so changing an IP is a restart,
not a rebuild.

## With the proxy in front

- Frontend container: leave `API_URL` empty. The app then calls `/api` and
  `/ws` on the proxy.
- API: leave `CORS_ORIGINS` empty. Browser and API share the proxy's origin.
- Edge: `API_URL=http://<proxy>`.
- Firewall: frontend `:80` and API `:8000` accept the proxy's IP only.

## Not done yet: TLS

This listens on plain HTTP. Until TLS is added, passwords, JWTs and the edge's
`X-Edge-Key` cross the network readable by anyone on the path.
