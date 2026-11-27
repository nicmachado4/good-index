# Taste by Nick

A standalone static site: the things Nick loves, kept in one place. No build step, no dependencies. `index.html` plus `photos/`.

## Deploy to GitHub Pages (about 2 minutes, no terminal needed)

1. On github.com, create a new repository called `taste-by-nick`. Keep it public: GitHub Pages needs a public repo on the free plan.
2. Open the new repo, click "Add file" > "Upload files", and drag in `index.html`, `.nojekyll`, and the `photos` folder. Commit.
3. Go to Settings > Pages. Under "Build and deployment", choose "Deploy from a branch", pick `main` and `/ (root)`, then Save.
4. The site goes live at `https://<your-username>.github.io/taste-by-nick/` within a minute or two.

## Add an item

Duplicate the `<article class="card">` block in `index.html`, update the number, text, facts and photos, and bump the item count at the top of the page.
