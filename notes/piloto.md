# Piloto do Experimento U

**Pergunta do piloto:** o instrumento funciona com este modelo? Ele **não** testa a hipótese. Com 40
itens, as diferenças entre condições são imprecisas demais para concluir algo, e não devem ser citadas
como resultado.

## Passos

Na pasta `rcr/`, com o Ollama aberto e o modelo baixado (`ollama pull llama3.2`):

```powershell
python pilot/run.py items    # congela 40 perguntas (uma vez só)
python pilot/run.py smoke    # 12 perguntas fáceis: tudo roda?
python pilot/run.py pilot    # as 40 perguntas; pode parar e rodar de novo, ele continua
python pilot/run.py report   # refaz o relatório
```

Os resultados ficam em `rcr/pilot/out/`, fora do git. Para testar outro modelo: `-m qwen2.5:3b`.

## Amostra

20 perguntas do TriviaQA (conhecimento) e 20 do GSM8K (matemática), sorteadas com a semente 2026. Estes
itens ficam **fora** do experimento confirmatório.

## Critérios, fixados antes de ver qualquer dado

| Verificação | Exigido | Se falhar |
|---|---|---|
| tentativas sem confiança | até 10% | modelo ignora o formato: usar um mais forte |
| valores distintos de confiança | 3 ou mais | confiança constante: não dá para medir o acesso |
| detectores ilegíveis | até 10% | contam como "sem erro": rever a instrução ou o modelo |
| detecções sem decisão utilizável | até 20% | rever a instrução do Decisor |
| acerto na primeira tentativa | 25% a 85% | trocar a dificuldade das perguntas |
| taxa de intervenção | 10% a 90% | detectores disparam sempre ou nunca |
| intervenções vazias | até 20% | rever o Sintetizador ou o filtro |
| intervenções que vazam a resposta | até 20% | o inconsciente está respondendo, não regulando |

O veredito é `GO` só se tudo passar. Os critérios não olham para as diferenças entre condições, para que
não haja a tentação de ajustar o experimento até a hipótese aparecer.

## Depois do piloto

1. Ler à mão umas 10 intervenções: elas mexem no processo ou dão a resposta disfarçada?
2. Usar a variação observada para calcular quantos itens o experimento de verdade precisa.
3. Registrar hipóteses, amostra e análise (OSF) e só então rodar com itens novos.
