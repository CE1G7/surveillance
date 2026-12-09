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
| `/healthz` | the proxy itself | monitoring |

## Ports

- `443`: everything, HTTPS only (TLS 1.2/1.3, HTTP/2, HSTS).
- `80`: redirects to `https://`, except `/healthz` (container healthcheck) and
  `/.well-known/acme-challenge/` (Let's Encrypt).

## Run (from `deploy/`)

```
cp ../proxy/.env.example .env      # set FRONTEND_UPSTREAM and API_UPSTREAM
mkdir -p certs acme                # certs/fullchain.pem + certs/privkey.pem, see below
docker compose -f docker-compose.proxy.yml up -d
```

The image holds the config; the certificate is mounted from `certs/` and is
never in git or the image. Without it nginx does not start. Upstream IPs are
read at container start, so changing one is a restart, not a rebuild.

## Certificate

**With a domain name (Let's Encrypt).** On the proxy host, with the proxy
running and the domain pointing at it:

```
certbot certonly --webroot -w ./acme -d console.example.com
cp /etc/letsencrypt/live/console.example.com/{fullchain,privkey}.pem certs/
docker compose -f docker-compose.proxy.yml exec proxy nginx -s reload
```

Renewal (`certbot renew`) works the same way; copy and reload after it.

**IP only, no domain (self-signed).** Browsers will warn until the certificate
is trusted on each machine:

```
openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=<proxy-ip>" \
  -addext "subjectAltName=IP:<proxy-ip>" \
  -keyout certs/privkey.pem -out certs/fullchain.pem
```

The edge device must trust it too: copy `fullchain.pem` to the Jetson and set
`REQUESTS_CA_BUNDLE=/path/to/fullchain.pem` (Python `requests` reads it).
Never turn verification off instead: the edge key would go to whoever answers.

## With the proxy in front

- Frontend container: leave `API_URL` empty. The app then calls `/api` on the
  proxy.
- Edge: `API_URL=https://<proxy>`.
- Firewall: frontend `:80` and API `:8000` accept the proxy's IP only.
  Traffic from the proxy to them is plain HTTP inside the private network.
