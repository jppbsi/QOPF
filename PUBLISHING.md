# Publishing QOPF on GitHub

1. Create a repository named `QOPF` on GitHub. Choose visibility according to your project's release authorization. Do not initialize with a README if using the commands below.
2. Extract this ZIP and open a terminal in the `QOPF` directory.
3. Review the code, results, third-party data permissions, funding acknowledgment and any grant-related publication requirements before making the repository public. No project license has been assigned because the rights holder must select one.
4. Run (replace `YOUR_USERNAME` with your GitHub username):

```bash
git init
git add .
git commit -m "Initial QOPF research release"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/QOPF.git
git push -u origin main
```

5. In repository Settings > Pages, choose Deploy from a branch, `main`, and `/ (root)`, then Save. The expected project URL is `https://YOUR_USERNAME.github.io/QOPF/` (subject to account and repository settings).

The README is also included in the GitHub Pages landing page. GitHub renders notebooks directly in the repository; the Pages site links to the underlying notebook file.
