# Literature review files

- `wos_records.csv`: the 1,731 Web of Science records left after removing three duplicates (query in Appendix A of the paper).
- `wos_screening_decisions.csv`: the 331 records that were read. Column `r2` is True when the record passed the second rule (its title and abstract were read), and `chk` is True when only its title was read as a check on that rule. Column `decision` gives "include" or the exclusion code E1 to E6.
- `included_studies_wos.csv`: the 25 included studies and their group in the review: A human authority at one decision point (12), B agents coordinating across firms (1), C delegation model (1), D frameworks and qualitative studies (9), E earlier reviews (2). Their full coding is Table 1 of the paper.

Screening was first done with the help of a large language model (Claude, Anthropic) and then checked by the first author.
