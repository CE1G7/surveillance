FROM nginx:1.27-alpine

# The nginx image renders /etc/nginx/templates/*.template into
# /etc/nginx/conf.d/ at start, substituting env vars. The filter limits that to
# *_UPSTREAM, so nginx's own $variables are never touched.
ENV NGINX_ENVSUBST_FILTER=_UPSTREAM \
    FRONTEND_UPSTREAM=frontend:80 \
    API_UPSTREAM=api:8000

RUN rm /etc/nginx/conf.d/default.conf
COPY templates/ /etc/nginx/templates/

EXPOSE 80 443

HEALTHCHECK --interval=30s --timeout=3s CMD wget -qO- http://127.0.0.1/healthz || exit 1
