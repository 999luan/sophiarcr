# Desenho experimental: o RCR produz assinaturas funcionais de consciência?

Base para o novo artigo. Leva a hipótese do PDF original do RCR ("emergent cognition can arise from recursive sublayers…") para uma forma testável, ancorada em Butlin et al. (2023).

**Título de trabalho:** *Does Recursive Refinement Produce Metacognitive Access? Testing Consciousness Indicator Properties in a Language-Agent Architecture*

---

## 1. Tese e escopo

**Premissa de trabalho (não testada aqui):** funcionalismo computacional. Se um sistema implementa as computações que as teorias científicas associam à consciência, ele tem as propriedades funcionais correspondentes. É a mesma premissa de Butlin et al. 2023. O artigo a declara como premissa e não a defende.

**Hipótese central:**
> A recursão metacognitiva (RCR) sobre estados intermediários produz assinaturas funcionais associadas à consciência de acesso e ao auto-monitoramento (C2, Dehaene et al. 2017). Essas assinaturas estão ausentes no processamento de passagem única e desaparecem quando o loop é removido ou lesionado.

**Fora do escopo:** consciência fenomenal, senciência e status moral. O artigo diz explicitamente que nenhum dos resultados, positivo ou negativo, decide essas questões.

**Contribuição metodológica:** *ter um módulo com o nome de uma função não é ter a função.* As propriedades indicadoras precisam ser verificadas **comportamentalmente e por ablação**, não creditadas pela arquitetura. O próprio protótipo serve de exemplo negativo: o `ReflexivoAgent` do Alma gerou 13,9 "reflexões" por mensagem, aninhadas até 17 níveis, sem conteúdo informativo.

---

## 2. Experimento 0: auditoria das 14 propriedades indicadoras

A lista segue Butlin et al. 2023 (arXiv:2308.08708). **Confira a redação exata na Tabela 1 do artigo antes de citar.**

Legenda da situação no `rcr` v0.1: **C** = presente por construção; **P** = parcial ou análogo; **A** = ausente; **N/A** = não se aplica a este nível de descrição.

| Indicador | Propriedade (resumo) | Situação no `rcr` v0.1 | Onde / o que falta | Teste |
|---|---|---|---|---|
| RPT-1 | Módulos de entrada com recorrência algorítmica | **P** | A recorrência está na subcamada meta e no nível do texto, não nos módulos de entrada | Exp. 2 |
| RPT-2 | Representações perceptuais organizadas e integradas | A |, |, |
| GWT-1 | Vários sistemas especializados operando em paralelo | **C** | Agentes lógico, afetivo e intuitivo em paralelo (`sophia.py`, `_propose`) | Auditoria |
| GWT-2 | Workspace de capacidade limitada (gargalo + atenção seletiva) | **P** | Consenso `top_m` ponderado pelo perfil = gargalo + seleção | Exp. 3 |
| GWT-3 | Broadcast global para todos os módulos | **A** | O estado fundido vai para a subcamada meta, mas **não volta aos agentes primários**. Falta uma rodada de broadcast | Exp. 3 (requer implementação) |
| GWT-4 | Atenção dependente de estado, consultando módulos em sequência | A | A Síntese não chama agentes específicos sob demanda | trabalho futuro |
| HOT-1 | Módulos de percepção generativos, top-down ou ruidosos | P | O agente de intuição em temperatura alta é um gerador ruidoso |, |
| HOT-2 | Monitoramento metacognitivo que separa representações confiáveis de ruído | **P (candidato principal)** | `K`, entropia semântica, gate | **Exp. 1** |
| HOT-3 | Agência guiada por formação de crenças, com disposição para atualizá-las conforme o monitoramento | P | O gate escolhe accept / refine / clarify a partir do monitoramento | Exp. 1-2 (subproduto) |
| HOT-4 | Codificação esparsa e suave ("espaço de qualidades") | N/A | Propriedade das representações internas do modelo |, |
| AST-1 | Modelo preditivo do próprio estado de atenção | A |, |, |
| PP-1 | Módulos de entrada com codificação preditiva | A |, |, |
| AE-1 | Agência: aprender com feedback e perseguir objetivos | P | O perfil atualiza com evidência, mas `update` não está ligado a `ask()`, e o aprendizado de "quando refinar" a partir de `Q` não está implementado | Exp. 4 (requer `Q`) |
| AE-2 | Corporificação: modelar contingências entre saída e entrada | A |, |, |

**Resultado esperado da auditoria:** por construção, 1 indicador claro (GWT-1) e vários parciais. A auditoria é honesta exatamente porque separa "tem o módulo" de "tem a propriedade". Os Exp. 1-3 testam os parciais mais promissores.

---

## 3. Experimento 1: acesso metacognitivo (HOT-2)

**Paradigma humano:** julgamentos de confiança depois de uma decisão. A sensibilidade metacognitiva mede se a confiança distingue acertos de erros: AUROC tipo 2, meta-d′ (Maniscalco & Lau 2012; Fleming & Lau 2014).

**Pergunta:** os sinais produzidos pelo loop distinguem as respostas certas das erradas do próprio sistema melhor do que os sinais de uma passagem única?

**Dados:** tarefas com gabarito, uma resposta curta e dificuldade variada.
- TriviaQA ou Natural Questions (factual);
- GSM8K (raciocínio com verificador);
- StrategyQA ou BoolQ (respostas sim/não, o que permite calcular meta-d′ formal, como na psicofísica).

**Sinais de monitoramento comparados (o mesmo item, a mesma resposta final):**

| Sinal | Origem | Papel |
|---|---|---|
| Confiança verbal (0-100) | 1 passagem | baseline ingênuo (auto-relato) |
| Log-probabilidade média dos tokens | 1 passagem, se o backend expuser | baseline interno |
| **Entropia semântica** (Kuhn et al. 2023) | N amostras | **baseline forte**: é preciso superá-lo com o mesmo número de chamadas |
| `κ` final, `Δκ`, `ρ̂`, número de iterações, motivo de parada | loop RCR | sinais do loop |
| Combinação (regressão logística, validação cruzada) | loop + amostras | ganho incremental |

**Métricas:** AUROC tipo 2 (principal), meta-d′/d′ (M-ratio) nas tarefas sim/não, ECE (calibração).

**Previsão (H1):** os sinais do loop têm AUROC2 maior que a confiança verbal e **acrescentam AUROC2 sobre a entropia semântica** com o mesmo número de chamadas.

**Falsificação:** se os sinais do loop não superam a entropia semântica com orçamento igual, o loop não traz acesso metacognitivo além do que a amostragem já dá. É um resultado nulo publicável, e importante.

---

## 4. Experimento 2: necessidade da recorrência (a dissociação tipo blindsight)

**Paradigma humano:** no mascaramento retroativo, a varredura feedforward continua permitindo categorizar o estímulo, mas a interrupção da recorrência elimina o relato consciente (Lamme & Roelfsema 2000; Lamme 2006). No blindsight, há desempenho acima do acaso sem acesso consciente nem confiança apropriada (Weiskrantz 1986).

**Manipulação:**
- **Dose:** k ∈ {0, 1, 2, 4} iterações de refinamento, com gate desligado (todos os itens passam pelo mesmo número de iterações).
- **Lesão com orçamento igual:** k = 2, mas o texto da crítica do agente de Reflexão é substituído por uma crítica de *outro item* (conteúdo irrelevante, mesmo tamanho). Isso separa "recorrência com conteúdo" de "mais tokens".
- **Controle de compute:** passagem única com o mesmo total de tokens (amostras extras e self-consistency).

**Medidas, para cada k:** acurácia de primeira ordem `A(k)` e sensibilidade metacognitiva `M(k)` (AUROC2 ou M-ratio, como no Exp. 1).

**Previsão (H2): dissociação.**
- `M(k)` cresce com k **mais do que** `A(k)`: o loop melhora sobretudo o *acesso* do sistema à confiabilidade do próprio estado, e menos a resposta em si.
- Em k = 0 aparece o padrão "blindsight": acurácia razoável com monitoramento perto do acaso.
- A lesão derruba `M` ao nível de k = 0 sem reduzir o custo.

**Falsificação:**
- `M(k)` não muda com k; **ou**
- o aumento de `M` é todo explicado pelo aumento de `A` (controle: M-ratio, ou AUROC2 recalculado em subconjuntos com a mesma acurácia); **ou**
- a lesão rende tanto quanto o loop intacto, caso em que o ganho vem de compute e não de recorrência com conteúdo.

**Este é o experimento que melhor liga o RCR à tese do PDF original**, porque testa se *a recorrência em si* é o que traz a propriedade.

---

## 5. Experimento 3: workspace global, gargalo e ignição (GWT-2, GWT-3)

**Paradigma humano:** a "ignição" global de Dehaene & Changeux (2011). Um conteúdo que entra no workspace é amplificado e fica disponível para todos os sistemas de uma vez, de modo não linear (tudo ou nada), enquanto conteúdos abaixo do limiar ficam locais.

**Implementação necessária:** uma **rodada de broadcast**. Depois do consenso, o estado fundido `P*` volta aos agentes primários, que respondem de novo condicionados a ele. Sem isso, o GWT-3 está ausente (ver auditoria).

**Tarefa de integração:** um fato decisivo para a resposta é dado **só ao contexto de um agente** (por exemplo, só o agente afetivo recebe o item de memória relevante). A saliência do fato é variada, por exemplo pela posição, pela redundância ou pelo peso do agente via perfil θ.

**Medidas:**
- P(fato usado na resposta final);
- P(fato usado por *cada* agente na rodada pós-broadcast);
- para cada nível de saliência e para `top_m` ∈ {1, 2, 3}.

**Previsão (H3):**
- com broadcast, o uso do fato pelos outros agentes segue uma função **não linear (sigmoide / bimodal)** da saliência, como na ignição;
- reduzir `top_m` (gargalo mais estreito) desloca o limiar;
- sem broadcast, os outros agentes nunca usam o fato.

**Falsificação:** a relação entre saliência e uso é linear e gradual (sem ignição), ou o gargalo não altera o limiar.

---

## 6. Experimento 4: monitoramento de conflito e adaptação (HOT-3, AE-1)

**Paradigma humano:** tarefa de Stroop e teoria do monitoramento de conflito, atribuída ao córtex cingulado anterior (Botvinick et al. 2001). O conflito é detectado e aumenta o controle. No **efeito Gratton** (Gratton, Coles & Donchin 1992), depois de um ensaio incongruente o próximo incongruente é resolvido melhor.

**Estímulos:** pares congruentes e incongruentes. A memória do usuário ou o contexto confirma ou contradiz o conhecimento paramétrico, ou duas pistas do contexto se contradizem. Podem ser sintéticos e controlados, ou vir de datasets de conflito de conhecimento.

**Implementação necessária:** a memória reflexiva `Q` persistindo entre ensaios. Registre (gatilho, Δκ, k, custo) e deixe o orçamento e os limiares do ensaio seguinte dependerem dela.

**Medidas:** taxa de refinamento do gate, iterações, acurácia e custo, em ensaios incongruentes vs. congruentes (efeito de conflito), e como função do tipo do ensaio anterior (efeito de sequência).

**Previsões (H4):**
- **efeito de conflito:** os ensaios incongruentes disparam mais refinamento e CLARIFY;
- **efeito Gratton:** com `Q` ativa, um incongruente depois de outro incongruente tem acurácia maior e/ou custo menor; sem `Q`, o efeito some.

**Falsificação:** não há efeito de conflito (o gate não detecta conflito), ou o efeito de sequência não depende de `Q`.

---

## 7. Regras comuns a todos os experimentos

- **O auto-relato nunca é evidência.** O que o modelo diz sobre o próprio estado ("estou refletindo", "sinto que…") não conta como dado; só contam medidas comportamentais e causais. LLMs reproduzem o discurso humano sobre consciência (Shanahan 2024).
- **Orçamento igual** em todas as comparações, contado em chamadas e em tokens.
- **2 a 3 modelos abertos** de famílias diferentes, rodando localmente (por exemplo Llama, Qwen e Gemma, na faixa de 7-9B), e de preferência um modelo maior via API, para checar se os efeitos se generalizam.
- **Sementes múltiplas**; os limiares são calibrados numa partição de desenvolvimento separada do teste.
- **Estatística:** IC por bootstrap pareado; modelos de efeitos mistos com item e modelo como efeitos aleatórios; correção de Holm; tamanhos de efeito.
- **Pré-registro** (OSF) das hipóteses H1, H4 e das análises antes de rodar o teste.
- Prompts, traces (`rcr` JSONL), código e dados brutos são publicados.

---

## 8. O que cada resultado permite afirmar

| Resultado | Afirmação permitida | Afirmação proibida |
|---|---|---|
| H1 e H2 positivos | "A recursão RCR realiza funcionalmente o indicador HOT-2, que depende causalmente do loop." | "O sistema tem consciência." |
| H2 positivo com lesão confirmando | "É a recorrência com conteúdo, não o compute extra, que produz o acesso metacognitivo." | "A recorrência textual é equivalente à recorrência cortical." |
| H3 positivo | "A arquitetura apresenta ignição tipo workspace global no nível funcional." | "Há um workspace global no sentido neural." |
| Resultados nulos | "Nomear módulos como metacognitivos não confere as propriedades. Os indicadores devem ser testados, e estes não se realizaram." |, |

Os dois lados são publicáveis. O resultado nulo também reforça a tese metodológica.

---

## 9. Objeções que o artigo deve tratar

1. **Os indicadores só valem o quanto valem as teorias**, que são contestadas. Resposta: o artigo testa as propriedades, não as teorias; a força de cada indicador é a da teoria de origem.
2. **IIT:** a consciência dependeria da estrutura causal física, não da organização funcional do software. Pela IIT, nenhum resultado aqui seria relevante. Declare isso.
3. **A recorrência acontece no nível do texto, fora da rede.** Ela é do mesmo tipo da recorrência de Lamme? Discuta a diferença entre "recorrência algorítmica" (o termo usado por Butlin) e recorrência neural. Os experimentos testam a primeira.
4. **Contaminação e imitação:** os modelos viram descrições de metacognição no treino. Por isso as medidas são de desempenho e de confiança comparadas com o gabarito, nunca de discurso.
5. **Antropomorfismo:** mantenha a linguagem funcional em todo o texto ("monitoramento", "acesso", "sinal"), nunca "a Sophia percebe" ou "a Sophia sente".

---

## 10. O que precisa ser implementado no `rcr`

| Item | Exp. | Esforço |
|---|---|---|
| Harness de avaliação (datasets, configurações, JSONL de resultados, tabela) | todos | médio |
| Elicitação de confiança verbal + logprobs quando o backend os expuser | 1 | baixo |
| AUROC2, meta-d′/M-ratio, ECE | 1, 2 | baixo |
| Varredura de k com o gate desligado + lesão da crítica | 2 | baixo |
| Rodada de broadcast `P*` → agentes primários | 3 | médio |
| Estímulos de integração com saliência controlada | 3 | médio |
| Memória reflexiva `Q` entre ensaios + política de orçamento | 4 | médio |
| Estímulos congruentes e incongruentes | 4 | médio |

**Ordem sugerida:** Exp. 0 + 1 + 2 formam o **Artigo 1** (saem das mesmas rodadas). Os Exp. 3 e 4 entram num segundo artigo ou numa versão estendida.

---

## 11. Referências a acrescentar ao `.bib` (conferir os dados antes)

- Maniscalco, B. & Lau, H. (2012). A signal detection theoretic approach for estimating metacognitive sensitivity from confidence ratings. *Consciousness and Cognition*, 21(1).
- Fleming, S. M. & Lau, H. (2014). How to measure metacognition. *Frontiers in Human Neuroscience*, 8.
- Lamme, V. A. F. & Roelfsema, P. R. (2000). The distinct modes of vision offered by feedforward and recurrent processing. *Trends in Neurosciences*, 23(11).
- Weiskrantz, L. (1986). *Blindsight: A Case Study and Implications*. Oxford University Press.
- Dehaene, S. & Changeux, J.-P. (2011). Experimental and theoretical approaches to conscious processing. *Neuron*, 70(2).
- Botvinick, M. M., Braver, T. S., Barch, D. M., Carter, C. S. & Cohen, J. D. (2001). Conflict monitoring and cognitive control. *Psychological Review*, 108(3).
- Gratton, G., Coles, M. G. H. & Donchin, E. (1992). Optimizing the use of information: strategic control of activation of responses. *Journal of Experimental Psychology: General*, 121(4).

Já estão no `.bib`: Butlin et al. 2023, Dehaene, Lau & Kouider 2017, Lamme 2006, Kuhn et al. 2023, Kadavath et al. 2022, Shanahan 2024, Tononi 2016.
