# --- dev: hot reload, source mounted -------------------------------------
FROM node:20-alpine AS dev
WORKDIR /app
COPY package.json ./
RUN npm install
COPY . .
EXPOSE 5173
CMD ["npm", "run", "dev"]

# --- build: produces static assets ---------------------------------------
FROM node:20-alpine AS build
WORKDIR /app
COPY package.json ./
RUN npm install
COPY . .
RUN npm run build

# --- prod: the proxy serves dist/, no node runtime in production ----------
FROM caddy:2-alpine AS prod
COPY --from=build /app/dist /srv
