# cocolearnsthings

A blog built with [Hugo](https://gohugo.io/) and the [github-style](https://github.com/MeiK2333/github-style) theme, deployed to GitHub Pages via GitHub Actions.

## Directory breakdown

```
.
|-- archetypes/       # Templates used when scaffolding new content (`hugo new content ...`)
|-- assets/
|   |-- css/custom.css     # Site styles (series tiles, Coco image, `#half` post images, embedded HTML files)
|   |-- embeds/            # Standalone HTML files, or folders with an HTML file and the files it loads, that posts show with the `embed` shortcode. Hugo rejects HTML files in content/.
|   |   |-- prompt-caching/    # Prompt caching lab: a page that calls Amazon Bedrock from the browser with the visitor's own key
|   |   |   |-- index.html         # Page text and the Content-Security-Policy that limits requests to Bedrock
|   |   |   |-- lab.js             # The two experiments, the Bedrock request and the usage bars
|   |   |   |-- lab.css            # Lab styles
|   |   |   |-- system-prompt.js   # Default shared system prompt (a fictional bookshop)
|   |   |-- can-i-run-this-model/   # GPU calculator: does a model fit on an Nvidia GPU, and how fast can it decode
|   |   |   |-- index.html         # Page, styles, the form and the table. It reads gpu_specs.csv each time it loads
|   |   |   |-- estimate.js        # The maths: memory required and tokens/s for each decoding method and drafter
|   |   |   |-- gpu_specs.csv      # Published GPU specs, one line per compute figure, with a source for each
|   |   |   |-- atkinson-hyperlegible-mono-*.woff2   # Page font (regular and bold), with its licence in atkinson-hyperlegible-mono-OFL.txt
|   |-- images/            # Source images (full-size avatar)
|-- content/
|   |-- _index.md     # Home page: title and README box text
|   |-- about.md      # About text. The home page shows it. Hugo builds no page for it (`[build]` in the front matter).
|   |-- posts/        # Blog posts. Write your writing here. Shown in the Writings tab.
|-- layouts/          # Overrides of github-style templates
|   |-- baseof.html   # Page skeleton; sets the `lang` attribute
|   |-- 404.html      # Not-found page; sets the `lang` attribute
|   |-- list.html     # List pages; a series folder inside posts/ renders like an article
|   |-- robots.txt    # Points search engines to the sitemap
|   |-- _partials/
|   |   |-- extended_head.html # Stylesheet (fingerprinted URL), description, share tags and JSON-LD for search engines
|   |   |-- head.html          # `<head>`; takes the page title from page-title.html
|   |   |-- page-title.html    # Page title. The home page title names the author and role.
|   |   |-- header.html        # Top bar with the site title as text
|   |   |-- menus.html         # Desktop tabs: Overview, Writings
|   |   |-- mobile-menus.html  # Mobile tabs: Overview, Writings
|   |   |-- overview.html      # Home: README box and About text box, no post list
|   |   |-- posts.html         # Writings list: a series folder is one entry with its posts nested below it
|   |   |-- user-profile.html  # Profile sidebar (bio, GitHub link) and main column
|   |-- _shortcodes/
|   |   |-- embed.html         # `{{< embed src="demo.html" title="..." height="900" >}}`: an HTML file from assets/embeds/ in an iframe. `src="demo/index.html"` also serves the other files of that folder
|-- libs/             # Code, environments and results behind the posts. One uv project per post or series. Hugo does not build it.
|   |-- README.md          # Index of projects and how to add one
|   |-- math-and-gpus/     # GEMM benchmarks for the Math and GPUs series (H100, Linux x86_64)
|-- static/           # Files copied as-is to the site root
|   |-- images/avatar.png  # 520px avatar for the profile sidebar
|   |-- images/coco.png    # 128px picture of Coco for the About text
|-- AGENTS.md         # Rules for coding agents and anyone editing the blog: development and post writing
|-- scripts/setup.sh  # One-time setup for a clone: Hugo, theme submodule and commit identity
|-- themes/github-style/   # github-style theme (git submodule)
|-- hugo.toml         # Site configuration (author, bio, job title, employer, avatar and GitHub user are in [params])
|-- .github/workflows/hugo.yml  # CI workflow that builds and deploys to GitHub Pages
```

## Local dev

Run the setup script once after cloning. It installs Hugo with Homebrew, pulls the theme and sets the commit identity:

```bash
scripts/setup.sh
```

Run the dev server:

```bash
hugo server -D
```

Then open **http://localhost:1313/**.

- `-D` includes draft posts — omit it to preview only what would actually be published
- The server live-reloads as you edit files under `content/`

## Theme overrides

The theme hard-codes the `post` section. This site uses `posts`. The overrides in
`layouts/_partials/` change this. When you update the theme (`git -C themes/github-style pull`),
compare each override with the theme file of the same name in
`themes/github-style/layouts/partials/` and copy the upstream changes across.

## Search engines

Each page tells search engines its title, description, share image and dates. The values come from these places:

- **Description:** `description` in the front matter of the page, about 150 characters. Every page needs one.
  The build fails and names the page when one is missing. The home page description is in `content/_index.md`.
- **Share image:** `cover = 'plot.png'` in the front matter, where the file is in the post folder. Without a cover, the avatar is the share image.
- **Author details:** `author`, `jobTitle`, `employer`, `employerURL` and `github` in `[params]` of `hugo.toml`.
  The home page title and the JSON-LD `Person` data use them.

The sitemap is at `/sitemap.xml`. To make Google index the site, add the site in
[Google Search Console](https://search.google.com/search-console) and submit the sitemap URL.

## Writing a series

1. Make a folder under `content/posts/`, for example `content/posts/math-and-gpus/`.
2. Add `_index.md` to the folder with the main article: title, date and text.
   Do not name it `index.md`. Hugo then treats the parts as files of one article, and their pages disappear.
   Writings shows the main article as one entry. Its page renders like a normal article.
3. Put `<!--more-->` after the intro paragraph in `_index.md`. Writings shows only the text above it.
   Without it, relative links in the intro go to the wrong page on the Writings page.
4. Add each part as a folder with an `index.md`, for example `part-1-the-naive-answer/index.md`.
   Writings shows the part titles as links under the main article, oldest first. It does not show their text.
5. A companion page of a part (for example `part-2-variants/index.md`, the code behind Part 2) is also a folder with an `index.md`.
   Put `[build]` with `list = 'never'` in its front matter. Hugo then builds the page, but Writings does not show it as a part.
   Link to it from the part that it belongs to.

## Writing a new post

```bash
hugo new content posts/my-post-title.md
```

This creates a new file in `content/posts/` using the archetype in `archetypes/default.md`. Set `draft = false` and fill in `description` in the front matter when it's ready to publish.

## Deployment

Pushing to `main` triggers `.github/workflows/hugo.yml`, which builds the site and publishes it to GitHub Pages. Make sure the repo's **Settings → Pages → Source** is set to **GitHub Actions**.
