# Paper source

`paper.html` + `paper.css` render to `Ozagho - Factor Structure v1.1.pdf`.
Figures are read from `../figures/`, which the repository tracks.

```bash
pip install weasyprint
cd paper && python -c "from weasyprint import HTML; HTML('paper.html').write_pdf('out.pdf')"
```

## Versions

- **v1.0** — submitted to SSRN 13 Dec 2026 as abstract 7822378.
- **v1.1** — replaces "available from the author on request" with the
  repository URL and a note that the price bars are not redistributed, and
  corrects the UCRE reference from the unpublished v1.0 whitepaper to
  SSRN 7822998 v1.3. Upload as a revision when SSRN approves the submission.

## A caution

Numbers in the prose are transcribed from analysis output; nothing here reads
the tables at render time. If the panel is refetched and a value moves, the
text will not notice.
