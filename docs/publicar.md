# Cómo publicar el repositorio y la página

## 1. Subir a GitHub

1. En GitHub (usuario JoeToribioFlores) crea un repositorio nuevo, por ejemplo `lsp-reconocimiento`, sin README ni licencia (ya vienen en la carpeta).
2. En una terminal, dentro de la carpeta `github_repo`:

```bash
git init
git add .
git commit -m "Tesis LSP: entrenamiento, modelo, datos preparados y página web"
git branch -M main
git remote add origin https://github.com/JoeToribioFlores/lsp-reconocimiento.git
git push -u origin main
```

Ningún archivo pasa de 10 MB, así que no hace falta Git LFS.

## 2. Publicar la página en Vercel

1. Entra a https://vercel.com con tu cuenta de GitHub.
2. **Add New → Project** y elige el repositorio `lsp-reconocimiento`.
3. En la configuración:
   - **Root Directory:** `web`
   - **Framework Preset:** Other
   - **Build Command** y **Output Directory:** vacíos
4. **Deploy**. Al terminar, Vercel da un enlace `https://<nombre>.vercel.app`.
5. Copia ese enlace en el README, en la línea "Página web".

Si quieres usar tu dominio, en el proyecto de Vercel ve a **Settings → Domains** y agrega un subdominio, por ejemplo `lsp.jamhouse-17.online`; Vercel indica el registro DNS que hay que crear.

La cámara solo funciona con HTTPS (Vercel ya lo da) o en `localhost`.
