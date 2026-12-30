# ---- Step 1: Build the app ----
FROM node:22-slim AS builder

WORKDIR /app

COPY package.json package-lock.json ./
RUN npm ci

COPY . .
# Relative URL: nginx sends /api and /data to the backend, so one image works on any host
ENV VITE_BE_APP_ENDPOINT=/
RUN npm run build

# ---- Step 2: Serve with nginx ----
FROM nginx:1.29-alpine

COPY --from=builder /app/dist /usr/share/nginx/html
# The nginx image fills in the variables of this template at start
COPY nginx.conf /etc/nginx/templates/default.conf.template
ENV BACKEND_URL=http://backend:8000 NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1

EXPOSE 80
