# From Open Loop to Closed Loop — Project Page

Project page for the ECCV 2026 paper **From Open Loop to Closed Loop: A Test-Time Iterative Optimization Framework for Reference-Consistent Image Generation**.

## Local preview

```bash
npm install
npm run dev
```

Open `http://localhost:3000/`.

## GitHub Pages build

```bash
npm run build:pages
```

The static site is exported to `out/` with the repository base path `/From-Open-Loop-to-Closed-Loop`.

For the existing code repository, add this site as `project-page/`, then place the included workflow at the repository root as `.github/workflows/deploy-pages.yml`. The workflow preserves the existing `Portrait/`, `Spatial/`, and `assets/` directories and builds only the project page. Enable **GitHub Actions** as the Pages source in the repository settings.

## Links

- [Paper](https://arxiv.org/abs/2607.04691)
- [Code](https://github.com/zzdrill/From-Open-Loop-to-Closed-Loop)
