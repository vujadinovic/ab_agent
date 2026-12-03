# Dogovor: data cleaning i statistički alati

## 1. Ko šta radi

- Korisnik šalje CSV i pitanje. Korisnik ne opisuje metrike.
- Kolega čita CSV i čisti podatke.
- Kolega nalazi kolonu sa grupom i kolone sa metrikama.
- Kolega određuje tip svake metrike.
- Statistički alati primaju očišćene podatke.
- Statistički alati ne čiste podatke.
- Oba dela su u istom Python paketu. Kolega importuje `ab_agent.stats`.

## 2. Ulaz u alate

- Kontinualna metrika: niz vrednosti za grupu A i niz vrednosti za grupu B.
  Poziv: `welch_t_test(values_a, values_b, metric=..., alpha=...)`.
- Binarna metrika: broj uspeha i ukupan broj za A i B.
  Poziv: `two_prop_z_test(successes_a, total_a, successes_b, total_b, metric=..., alpha=...)`.
- Nizovi mogu biti liste ili numpy nizovi.
- U podacima nema `NaN` vrednosti.
- Grupa A je uvek kontrolna grupa.
- Za sada postoje samo dve grupe.

## 3. Izlaz iz alata

- Svaki test vraća `CommonResultScheme` (`src/ab_agent/stats/result.py`).
- `effect` je uvek B − A.
- `n_a` i `n_b` su broj jedinica koje je test koristio.
- Uporedite `n_a` i `n_b` sa brojem pre čišćenja. Velika razlika znači da je čišćenje izbacilo previše podataka.
- `to_dict()` vraća obične Python tipove, bez numpy tipova.
- `to_dict()` sadrži i polje `significant`. Ono je `True` kada je `p_value < alpha`.

## 4. Šta kolega predaje za svaku metriku

- `name`: ime kolone iz CSV-a.
- `type`: `binary` ili `continuous`.
- Podatke po grupi: nizove, ili uspehe i ukupan broj.
- Broj redova pre i posle čišćenja.

Tip određuje koji test agent poziva.

## 5. Šta agent određuje iz pitanja

- Pravac metrike: `positive` (veće je bolje) ili `negative` (manje je bolje).
- Koja metrika je primarna, a koje su guardrail.
- Ako agent nije siguran, pita korisnika. Agent ne pogađa.
- Pravac ide u `ship_decision`.

## 6. Redosled koraka kod agenta

1. Kolega čisti CSV i predaje metrike.
2. Agent iz pitanja određuje pravac i primarnu metriku, ili pita korisnika.
3. SRM provera. Ako SRM postoji, agent staje.
4. Test za svaku metriku.
5. Korekcija za više metrika: samo za sekundarne metrike (sve osim primarne i guardrail metrika), ako ih ima 2 ili više. Podrazumevano Benjamini-Hochberg. Primarna i guardrail metrike se ne koriguju.
6. Provera power-a ako rezultat nije značajan.
7. `ship_decision`.

## 7. Otvorena pitanja

- Da li eksperiment može imati više od dve grupe?
- Kako kolega određuje tip metrike (npr. samo 0/1 znači binarna)?
