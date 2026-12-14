# --- dev: hot reload, source mounted -------------------------------------
FROM node:20-alpine AS dev
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
EXPOSE 5173
CMD ["npm", "run", "dev"]

# --- build: produces static assets ---------------------------------------
FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

# --- prod: static files only, no node runtime in production ----------------
# Plain file server on :80. TLS and routing to the API belong to the proxy.
FROM caddy:2-alpine AS prod
COPY --from=build /app/dist /srv
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod 755 /usr/local/bin/docker-entrypoint.sh
# API_URL is read at container START (written to /srv/config.js),
# so the same image works with or without the proxy in front.
ENV API_URL=""
EXPOSE 80
CMD ["docker-entrypoint.sh"]
