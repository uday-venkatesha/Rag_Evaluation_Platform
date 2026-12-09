# The image for the dashboard. (Phase 12)
#
# Stage 1 (build): Node.js turns our TypeScript + React code into plain
#                  HTML/CSS/JavaScript files (`npm run build` -> dist/).
# Stage 2 (serve): a tiny web server (nginx) hands those files to browsers.
#                  No Node.js in the final image: it's not needed to SERVE files.

# ---------- Stage 1: build ----------
FROM node:24-alpine AS build
WORKDIR /app

# Dependencies first (cached until package*.json change), then the code.
COPY package.json package-lock.json ./
# `npm ci` = install EXACTLY what package-lock.json says (like uv sync --frozen).
RUN npm ci

COPY . .
# The API address is baked into the JavaScript at build time.
# The browser calls it, so it's the address as seen FROM YOUR BROWSER.
ARG VITE_API_URL=http://localhost:8001
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

# ---------- Stage 2: serve ----------
FROM nginx:1.29-alpine AS serve
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
