# Sophia: metacognição e controle inconsciente em agentes de linguagem

Projeto de pesquisa que testa se organizar um agente de linguagem em níveis, com monitoramento e
controle sobre o próprio processamento, produz propriedades funcionais que teorias científicas
associam à consciência. O projeto **não** afirma nem testa consciência fenomenal.

> **Estado:** o código e o protocolo foram testados só com um modelo simulado. Ainda não há
> resultados empíricos.

## Por onde começar

| Pasta | Conteúdo |
|---|---|
| [`paper/proposta/proposta.pdf`](paper/proposta/proposta.pdf) | Pré-projeto em português: pergunta, hipóteses, método e cronograma. **Comece aqui.** |
| [`paper/main.pdf`](paper/main.pdf) | Manuscrito da arquitetura, em inglês (em revisão) |
| [`rcr/`](rcr/) | Implementação em Python e ferramenta dos experimentos |
| [`notes/`](notes/) | Desenho detalhado dos experimentos |

## Os experimentos

1. **Acesso metacognitivo:** os sinais do laço de reflexão separam acertos de erros melhor do que a amostragem com o mesmo custo?
2. **Necessidade da recorrência:** o efeito cresce com as iterações e some quando a crítica vem de outro item?
3. **Influência sem acesso:** entidades inconscientes que alteram a memória e a estratégia do agente, nunca a resposta, melhoram o desempenho sem melhorar a metacognição dele?

## Rodar

Requer Python 3.10 ou mais recente. Para usar um modelo local, instale também o [Ollama](https://ollama.com).

```bash
cd rcr
pip install -e ".[dev]"
pytest

ollama pull llama3.2
rcr exp urun examples/exp_items_sample.jsonl -m ollama:llama3.2 --out u_pilot.jsonl
rcr exp ureport u_pilot.jsonl --out u_pilot.md
```

## Compilar os PDFs

```bash
cd paper/proposta && latexmk -pdf proposta.tex
cd .. && latexmk -pdf main.tex
```

## Licença

- **Código** (`rcr/`): [MIT](rcr/LICENSE).
- **Textos e figuras** (`paper/` e `notes/`): [CC BY 4.0](LICENSE-TEXTS.md). Você pode usar e adaptar, desde que cite o autor.
