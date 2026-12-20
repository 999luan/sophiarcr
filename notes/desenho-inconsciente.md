# Desenho: agente consciente regulado por entidades inconscientes (Experimento U)

Implementação: `rcr/src/rcr/experiments/unconscious.py`. Comandos: `rcr exp urun` e `rcr exp ureport`.

## A ideia (nas palavras do projeto)

Inspirada em Jung: o consciente trabalha como uma IA normal, enquanto várias entidades no inconsciente,
uma para cada tipo de processamento, monitoram e direcionam esse trabalho. **Elas não mexem no resultado;
mexem na execução** (a memória e o modo de trabalhar) quando ela está errada ou dá maus resultados.
O consciente não sabe da intervenção, ou sabe só em baixo nível.

Jung entra como **origem e motivação** (a função compensatória do inconsciente). As afirmações técnicas
são feitas nos termos da ciência cognitiva atual (tabela abaixo).

## Arquitetura

```
             ┌──────────── INCONSCIENTE ────────────┐
             │  entidade lógica:        Detector → Decisor ─┐
 rastro de C │  entidade conhecimento:  Detector → Decisor ─┼─► Sintetizador ──► reescreve M e P
 ──────────► │  entidade interpretação: Detector → Decisor ─┘   (único que escreve)    │
             └──────────────────────────────────────┘                                  │
                                                                                       ▼
            CONSCIENTE (C): responde com memória de trabalho M e estratégia P ◄────────┘
```

- **Consciente (C).** Um agente LLM comum. Recebe a pergunta, a memória de trabalho M (até 5 notas) e a
  estratégia P. Produz resposta, raciocínio e confiança verbal, que é o seu relato.
- **Entidades inconscientes.** Uma por tipo de processamento; no piloto em perguntas e respostas,
  *lógica*, *conhecimento* e *interpretação da pergunta*. Cada entidade tem dois agentes:
  - o **Detector** lê o processo de C e responde ERRO sim/não, SINAL de 0 a 1 e o PROBLEMA, sem citar
    nenhuma resposta;
  - o **Decisor** só age se o seu Detector disparou e propõe uma mudança de *processo*: adicionar ou
    remover um item de memória, ou mudar a estratégia.
- **Sintetizador do inconsciente.** É o único que escreve. Junta as propostas, resolve conflitos e
  reescreve M e P. Depois C refaz a tarefa do zero.

| Sophia | Ciência cognitiva |
|---|---|
| várias entidades em paralelo, um consciente | espaço de trabalho global (Baars, Dehaene): processadores inconscientes especializados |
| Detector | monitoramento de erro e conflito (cingulado anterior; Botvinick et al., 2001) |
| Decisor | controle metacognitivo (Nelson & Narens, 1990); sistema supervisor (Norman & Shallice) |
| Sintetizador mexe na memória, não na resposta | *priming* e reconsolidação: o conteúdo surge sem a fonte |
| "saber só em baixo nível" | *feeling of knowing* (Koriat), consciência periférica (Mangan), marcadores somáticos (Damasio) |
| entidades lógica / conhecimento / interpretação | eco das funções de Jung (pensamento, sensação, intuição) |

## Condições do piloto (mesmos itens)

| Condição | O consciente recebe |
|---|---|
| `c0` | primeira tentativa (M vazio) |
| `retry` | uma segunda tentativa com o mesmo M e o mesmo P: controla o efeito de "tentar de novo" |
| `silent` | o M e o P reescritos pelo inconsciente, sem aviso |
| `feeling` | o mesmo que `silent`, mais "sensação vaga de que algo está errado, intensidade s" (s = maior SINAL), sem conteúdo |
| `explicit` | o mesmo que `silent`, mais os problemas encontrados e o aviso de que memória e estratégia foram ajustadas |
| `lesion` | a intervenção escrita para **outro** item, aplicada em silêncio quando o próprio inconsciente interveio (mesma quantidade de manipulação, conteúdo errado) |

`silent`, `feeling` e `explicit` usam **a mesma** intervenção: só o acesso muda.

## Medidas e previsões

- **Desempenho A:** acurácia.
- **Acesso metacognitivo M:** AUROC tipo 2 da confiança verbal de C, que mede se a confiança separa
  acerto de erro. Também se reporta o ECE.
- **O próprio inconsciente:** AUROC do SINAL de cada entidade para os erros de C0, a taxa de intervenção
  quando C0 erra e quando acerta, e o custo em chamadas.

O padrão previsto, que caracteriza *influência sem acesso*:

| contraste (vs. `retry`) | ΔA | ΔM |
|---|---|---|
| `silent` | > 0 | ≈ 0 |
| `feeling` | > 0 | > 0 (parcial) |
| `explicit` | > 0 | > 0 |
| `lesion` | ≈ 0 | ≈ 0 |

**Falsificação.**
- Se `silent` não superar `retry` nem `lesion`, o inconsciente não regula o processo.
- Se `silent` já elevar ΔM tanto quanto `explicit`, não há dissociação entre influência e acesso. É um
  resultado válido, mas a analogia com o processamento implícito cai.

## Proteções contra "o inconsciente sabe a resposta"

1. **Formato restrito:** as entidades só propõem lembretes, remoções e estratégia.
2. **Filtro em tempo de execução, sem gabarito:** remove linhas do tipo "the answer is…".
3. **Auditoria posterior com gabarito,** que nunca é usada durante a execução. Marca intervenções que
   contêm a resposta (ignorando palavras que já estão na pergunta). O relatório mostra quantas vazaram e
   recalcula `silent − retry` sem esses itens.
4. **A lesão:** a mesma manipulação com o conteúdo errado.

## Fases

- **Fase 1, o piloto:** entidades guiadas por instruções, sem treino. Testa se a *arquitetura* produz o
  padrão previsto. Custo por item: 1 tentativa inicial + 3 detectores + (0 a 3 decisores) + (0 ou 1)
  síntese + 4 tentativas + 1 lesão. Isso dá cerca de 9 a 13 chamadas por item; 50 itens são
  aproximadamente 500 a 650 chamadas.
- **Fase 2, entidades treinadas:**
  - o Detector, por treino supervisionado em rastros rotulados (o precedente é o *process reward model*:
    Lightman et al., 2023, "Let's Verify Step by Step");
  - o Decisor e o Sintetizador, com exemplos de correções que funcionaram ou com aprendizado por reforço.
  - Os itens de treino ficam separados dos itens de teste.
  - O que se compara é o inconsciente treinado contra o guiado por instruções.

## Como rodar (fim de semana)

```powershell
ollama pull llama3.2
rcr exp urun examples/exp_items_sample.jsonl -m ollama:llama3.2 --out u_pilot.jsonl --limit 12
rcr exp ureport u_pilot.jsonl --out u_pilot.md
```

Depois do teste de fumaça, rode o piloto com 50 itens ou mais:

```powershell
rcr exp fetch triviaqa --n 50 --out items.jsonl
```

Esse comando precisa de `datasets`. Depois rode `urun` sobre `items.jsonl`.

## Limitações

- O consciente e as entidades são o **mesmo modelo** no piloto. É uma escolha de simplicidade; a fase 2
  pode usar modelos diferentes.
- A ΔM pode refletir parcialmente a ΔA, e o meta-d′/M-ratio ainda falta.
- **Cópia do sinal:** em `feeling` e `explicit`, C pode só repetir na confiança o sinal recebido. O
  relatório traz o AUROC do sinal sozinho (*echo baseline*); só o que o exceder indica integração.
- ΔM ≈ 0 em `silent` exige teste de equivalência com margem pré-registrada, ainda não implementado.
- Um único ciclo inconsciente por item; várias rodadas ficam para depois.
- A confiança verbal é um relato comportamental pontuado contra o gabarito, **não** evidência de estados
  internos.
