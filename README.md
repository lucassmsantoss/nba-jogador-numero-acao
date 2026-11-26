# Jogador, número da camisa e ação em partidas da NBA com YOLO26

**Trabalho Final – Visão Computacional (PPGTI3007), PPGTI/UFRN, 2026.2**
Prof. Helton Maia · Aluno: Lucas Medeiros dos Santos

Categoria do trabalho: **Detecção de Objetos** (com rastreamento e leitura de texto no pós-processamento).

| | |
|---|---|
| Dataset | [basketball-player-detection-3](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo) (Roboflow Universe, CC BY 4.0) |
| Vídeo de demonstração | [`videos/saida/video_final.mp4`](videos/saida/video_final.mp4) |
| Modelos finais | [`modelos/`](modelos/) |
| Como reproduzir | [seção 5](#5-como-reproduzir) |

---

## Resumo

Este trabalho constrói um sistema que, a partir de imagens de transmissão de jogos da NBA, localiza jogadores, árbitros,
bola e aro, identifica a **ação** do jogador (posse de bola, arremesso, toco) e lê o **número da camisa**, produzindo um
vídeo anotado da jogada. O detector principal é um YOLO26 ajustado (*fine-tuning*) em 654 imagens. O diagnóstico do
primeiro modelo mostrou que ele **não encontrava nenhum número de camisa** (mAP = 0) e confundia torcedores com árbitros.
Para o número, propusemos uma **detecção em duas etapas** (pessoa → recorte em resolução cheia → detector de número), que
achou 93% dos números do teste; para os árbitros, um filtro de confiança e de quantidade zerou os falsos positivos. Entre os
experimentos, o **YOLO26s a 640 px** foi o melhor detector (mAP50-95 de 0,60 no teste, contra 0,43 do baseline). A leitura
do número por OCR acertou 46% dos recortes isolados (84% quando consegue ler), e a votação ao longo dos quadros do vídeo
compensa parte dessas falhas.

---

## 1. Introdução

### 1.1 Problema

Em análise esportiva, saber **quem** é cada jogador e **o que** ele está fazendo em cada momento é a base para estatísticas
automáticas (arremessos por jogador, tempo de posse, tocos), para gerar destaques e para apoiar a arbitragem. Em vídeo de
transmissão isso é difícil: a câmera é aberta, os jogadores são pequenos, se sobrepõem o tempo todo, e o número da camisa
ocupa poucos pixels e muitas vezes está de lado, borrado ou escondido.

### 1.2 Objetivo

Desenvolver um pipeline de visão computacional que, para cada quadro de uma jogada:

1. detecte jogadores, árbitros, bola, aro e cesta convertida;
2. reconheça a ação do jogador (posse de bola, arremesso, bandeja/enterrada, toco);
3. identifique o jogador pelo **número da camisa**;
4. mantenha a identidade de cada jogador ao longo do tempo (rastreamento);
5. gere um vídeo anotado da jogada.

### 1.3 Perguntas investigadas

- Qual o desempenho de um YOLO pequeno treinado com apenas 654 imagens, e quais classes são fáceis ou difíceis?
- Um modelo maior ou uma resolução de entrada maior melhoram objetos pequenos (bola, número)?
- Como detectar e ler um número de ~25 px em imagens 1920x1080 com uma GPU de 4 GB?

---

## 2. Desenvolvimento e técnicas utilizadas

### 2.1 Dados

O dataset **basketball-player-detection-3** (Roboflow Universe, licença CC BY 4.0) tem **654 imagens** 1920x1080 tiradas de
21 trechos curtos de transmissões de jogos dos playoffs do Boston Celtics (contra New York Knicks e Orlando Magic), anotadas
com caixas em 10 classes. A divisão do autor é feita **por trecho de vídeo**, então nenhum trecho aparece em mais de um
conjunto (sem vazamento): **464 treino, 96 validação e 94 teste** (o teste tem 3 trechos).

| Classe | Treino | Validação | Teste | Total | Área média da caixa (% da imagem) |
|---|---:|---:|---:|---:|---:|
| `player` | 4301 | 908 | 896 | 6105 | 1,36% |
| `number` | 2855 | 522 | 567 | 3944 | **0,03%** |
| `referee` | 1221 | 287 | 280 | 1788 | 0,95% |
| `rim` | 455 | 96 | 93 | 644 | 0,07% |
| `ball` | 432 | 88 | 88 | 608 | **0,05%** |
| `player-in-possession` | 86 | 17 | 18 | 121 | 1,39% |
| `player-jump-shot` | 72 | 17 | 16 | 105 | 1,40% |
| `player-shot-block` | 64 | 9 | 14 | 87 | 2,21% |
| `ball-in-basket` | 33 | 9 | 8 | 50 | 0,21% |
| `player-layup-dunk` | 33 | **0** | **0** | 33 | 1,90% |

Pontos que orientam a análise:

- **Objetos muito pequenos:** o número da camisa ocupa em média 0,03% da imagem (~25 px de altura) e a bola 0,05%.
- **Classes de ação raras:** as ações têm de 33 a 121 exemplos, contra 6105 de `player`. A classe `player-layup-dunk` não tem
  nenhum exemplo na validação nem no teste, então **não pode ser avaliada**.
- **Pouca diversidade:** são só 21 cenas, e quadros do mesmo trecho são muito parecidos. Validação e teste têm 3 trechos cada,
  o que deixa as métricas instáveis (ver seção 3.7).
- **O dataset marca onde está o número, mas não qual é o número.** Para medir a leitura, anotamos manualmente uma amostra
  (seção 2.6).

### 2.2 Visão geral do pipeline

```mermaid
flowchart LR
    A["Quadro 1920x1080"] --> B["Detector YOLO26s<br/>640 px, 10 classes"]
    B --> C["Filtro de árbitros<br/>conf ≥ 0,45 e máx. 3"]
    C --> D["ByteTrack<br/>ID por jogador"]
    D --> E["Recorte do jogador<br/>em resolução cheia"]
    E --> F["Detector de número<br/>YOLO26n 320 px"]
    F --> G["EasyOCR<br/>só dígitos"]
    G --> H["Votação do número<br/>por ID"]
    D --> I["Suavização<br/>temporal da ação"]
    H --> J["Vídeo anotado"]
    I --> J
```

O código do pipeline está em [`src/pipeline_basquete.py`](src/pipeline_basquete.py) e
[`src/numero_cascata.py`](src/numero_cascata.py). Os experimentos estão nos notebooks da pasta [`notebooks/`](notebooks/).

### 2.3 Detector principal: YOLO26 com *fine-tuning*

Usamos a família **YOLO26** da Ultralytics, detector de um estágio que prevê caixas e classes em uma única passada pela
rede. Partimos dos pesos pré-treinados no COCO (*transfer learning*) e ajustamos as 10 classes do dataset. Configuração
comum a todos os treinos (escolhida para caber nos 4 GB de uma NVIDIA GTX 1650):

| Parâmetro | Valor |
|---|---|
| Épocas | até 80, com parada antecipada (*patience* = 20) |
| Batch | 8 (4 no modelo a 960 px) |
| Otimizador e taxa de aprendizado | automáticos da Ultralytics (lr0 = 0,01) |
| Aumento de dados | padrão da Ultralytics no treino (mosaico, espelhamento horizontal, variação de cor) |
| Precisão mista (AMP) | ligada |
| Semente | 42 (mesma em todos os experimentos) |

Foram comparadas três configurações: **`yolo26n` a 640 px** (baseline), **`yolo26s` a 640 px** (modelo maior) e
**`yolo26n` a 960 px** (resolução maior), para separar o efeito da capacidade do modelo do efeito da resolução.

### 2.4 Número da camisa em duas etapas (cascata)

O baseline não detectou nenhum número (seção 3.1). Na imagem reduzida para 640 px, um número de ~25 px fica com ~8 px.
A solução foi dividir o problema:

1. o detector principal encontra a **pessoa** (jogador em qualquer ação ou árbitro);
2. a pessoa é **recortada da imagem original em resolução cheia**, com 10% de margem;
3. um **segundo detector** (`yolo26n`, 320 px, uma classe), treinado só em recortes de pessoas, encontra o número dentro do
   recorte. No recorte o número ocupa ~10–15% da altura, um objeto de tamanho médio.

O dataset da segunda etapa foi **gerado automaticamente a partir dos rótulos existentes**, sem nenhuma anotação nova:
para cada pessoa rotulada, o recorte recebe as caixas de número cujo centro está dentro dela. Recortes sem número (jogador
de lado, por exemplo) entram como exemplos negativos, para o modelo não inventar números. A divisão treino/validação/teste
original é mantida.

| Conjunto | Recortes | Números | Recortes sem número |
|---|---:|---:|---:|
| Treino | 5775 | 3559 | 2606 |
| Validação | 1238 | 615 | 657 |
| Teste | 1223 | 708 | 579 |

![Recortes de treino com a caixa do número](relatorio/figuras/03_recortes_treino_numero.png)

### 2.5 Rastreamento e associação número → jogador

O **ByteTrack** (integrado à Ultralytics) dá um ID a cada jogador e o mantém entre quadros, associando também as detecções
de baixa confiança, o que ajuda quando o jogador fica parcialmente encoberto. Como o número é procurado **dentro do recorte
de cada jogador rastreado**, a associação número → jogador é direta.

### 2.6 Leitura do número: OCR com votação

O recorte do número é ampliado para 64 px de altura, convertido para tons de cinza e lido pelo **EasyOCR** (detector de
texto CRAFT + reconhecedor CRNN), restrito aos dígitos 0–9. Leituras com mais de 2 dígitos são descartadas. Como uma única
leitura é pouco confiável, cada jogador acumula leituras ao longo do vídeo, ponderadas pela confiança do OCR, e o número
final é o mais votado com **pelo menos 2 leituras iguais**.

Para medir o OCR isoladamente, sorteamos 150 caixas `number` reais e anotamos à mão o número de cada uma. Usamos caixas do
gabarito (e não do detector) para medir só a leitura, sem misturar com erros de detecção. Como o OCR é pré-treinado e não
aprende com o dataset, usar recortes do conjunto de treino não causa vazamento.

### 2.7 Filtro de falsos árbitros

O baseline marcava como `referee` pessoas de roupa escura em pé na lateral ou na arquibancada. Duas regras simples resolvem:

- **limiar de confiança próprio** para `referee`: 0,45 (o padrão das outras classes é 0,25);
- **no máximo 3 árbitros por quadro**, o número de árbitros em um jogo da NBA (ficam os 3 mais confiantes).

### 2.8 Suavização temporal da ação

As classes de ação do detector "piscam" de um quadro para outro. Uma ação só é mostrada se aparecer em pelo menos 3 dos
últimos 7 quadros daquele jogador, e fica na tela por mais 12 quadros depois da última detecção.

### 2.9 Protocolo de avaliação

- **Métricas de detecção:** precisão, recall, mAP50 e mAP50-95, gerais e por classe, calculadas pela Ultralytics. O mAP50-95
  é a média do AP em limiares de IoU de 0,50 a 0,95 e é a métrica principal de comparação.
- **Seleção de modelo** pela validação; **resultados reportados no teste**, que não foi usado para treinar nem para escolher
  a época.
- **Número, ponta a ponta:** um número do gabarito conta como encontrado se alguma caixa prevista o cobre com IoU ≥ 0,3.
- **Árbitro:** uma detecção é verdadeira se cobre um árbitro do gabarito com IoU ≥ 0,5.
- **Tempo de inferência:** milissegundos por imagem na GTX 1650, só a passada da rede.

---

## 3. Resultados

### 3.1 Baseline (`yolo26n`, 640 px)

No teste, o baseline teve **mAP50 de 0,61 e mAP50-95 de 0,43** (precisão 0,60, recall 0,58). As classes grandes e bem
representadas foram bem: `player` 0,75 e `referee` 0,78 de mAP50-95. Dois problemas ficaram claros:

1. **Nenhum número foi detectado:** mAP = 0 e, na matriz de confusão, todos os 567 números do teste foram perdidos. Sem caixa de
   número, o OCR nunca roda, e nenhum número aparecia no vídeo.
2. **Falsos árbitros:** pessoas de roupa escura fora da quadra eram marcadas como `referee`, como no canto superior direito
   da figura abaixo.

![Predições do baseline em uma imagem do teste](relatorio/figuras/01_baseline_exemplo_teste.jpg)

![mAP50-95 por classe do baseline no teste](relatorio/figuras/02_baseline_por_classe_teste.png)

### 3.2 Experimentos: tamanho do modelo e resolução

| Experimento | Modelo | Entrada | Épocas | Treino | Precisão | Recall | mAP50 | **mAP50-95** | Inferência |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | yolo26n | 640 | 80 | 25 min | 0,597 | 0,578 | 0,609 | 0,427 | 8,7 ms |
| **s_640** | **yolo26s** | **640** | 61 | 104 min | 0,790 | **0,763** | **0,806** | **0,603** | 12,0 ms |
| n_960 | yolo26n | 960 | 79 | 58 min | **0,831** | 0,698 | 0,802 | 0,581 | 14,4 ms |

*Conjunto de teste. Inferência na GTX 1650.*

![Comparação dos experimentos](relatorio/figuras/04_comparacao_experimentos.png)

mAP50-95 por classe no teste:

| Classe | Instâncias no teste | baseline | s_640 | n_960 |
|---|---:|---:|---:|---:|
| `player` | 896 | 0,750 | 0,801 | **0,810** |
| `referee` | 280 | 0,779 | 0,831 | **0,834** |
| `rim` | 93 | 0,603 | **0,715** | 0,660 |
| `number` | 567 | 0,000 | 0,524 | **0,553** |
| `ball` | 88 | 0,245 | 0,458 | **0,519** |
| `player-shot-block` | 14 | 0,472 | **0,703** | 0,558 |
| `player-jump-shot` | 16 | 0,551 | **0,658** | 0,636 |
| `player-in-possession` | 18 | 0,332 | **0,452** | 0,395 |
| `ball-in-basket` | 8 | 0,108 | **0,285** | 0,265 |
| `player-layup-dunk` | 0 | – | – | – |

As duas variações melhoraram muito sobre o baseline (+0,15 a +0,18 de mAP50-95). O **`yolo26s` a 640 px** teve o melhor
resultado geral e foi escolhido como **detector final**. O `yolo26n` a 960 px ficou próximo, foi melhor nos objetos
pequenos (`ball`, `number`) e treinou em metade do tempo. As ações (posse, arremesso, toco) se beneficiaram mais da
capacidade do modelo do que da resolução.

A matriz de confusão do `yolo26s` mostra onde estão os erros que sobraram:

![Matriz de confusão normalizada do yolo26s no teste](relatorio/figuras/05_matriz_confusao_s640_teste.png)

As **ações são confundidas com "jogador" comum**: 56% da posse de bola, 44% dos arremessos e 64% dos tocos foram previstos
como `player`. A ação é uma distinção fina sobre a mesma pessoa, com pouquíssimos exemplos. Já `ball` é perdida como fundo
em 20% dos casos.

### 3.3 Número da camisa: detecção em duas etapas

Comparação ponta a ponta no teste (pessoas encontradas pelo detector principal, sem usar o gabarito no meio):

| Versão | Números encontrados | Recall | Precisão |
|---|---:|---:|---:|
| v1: classe `number` do detector baseline (imagem inteira a 640 px) | 0 / 567 | 0,00 | – |
| **v2: duas etapas (recorte da pessoa em resolução cheia)** | **528 / 567** | **0,93** | **0,91** |

Avaliado só nos recortes de teste, o detector da segunda etapa teve precisão 0,91, recall 0,96, mAP50 0,98 e mAP50-95 0,70,
com 2,3 ms por recorte.

![Números encontrados pela cascata (verde) em uma imagem do teste](relatorio/figuras/06_cascata_numero_exemplo.png)

Observação importante: os modelos maiores da seção 3.2 também aprenderam a classe `number` (mAP50 de 0,91 no `yolo26s` e
0,93 no `yolo26n` a 960 px). Ou seja, a falha do baseline não vinha só do tamanho do número em pixels, mas da combinação de
modelo pequeno com resolução baixa. A cascata continua vantajosa: com um detector leve (`yolo26n`, 5 MB) ela encontra os
números com recall de 0,93 sem exigir um detector principal maior, e o recorte em resolução cheia também entrega ao OCR uma
imagem melhor do número.

### 3.4 Leitura do número (OCR)

Dos 150 recortes sorteados, 136 foram anotados (mediana de 35 px de altura).

| Medida | Resultado |
|---|---:|
| Acurácia exata (número inteiro correto) | **45,6%** (62/136) |
| Recortes sem nenhuma leitura | 45,6% (62/136) |
| Leituras erradas | 8,8% (12/136) |
| Acurácia quando o OCR lê algo | **83,8%** (62/74) |
| Acurácia em números de 1 dígito / 2 dígitos | 49,4% (89) / 39,1% (46) |

O OCR raramente **inventa** um número errado. O problema principal é **não ler nada** em recortes borrados, inclinados ou
parcialmente encobertos. Entre as leituras erradas, o caso típico é ler só um dos dois dígitos (23 → 3, 42 → 6).

![Exemplos de erros do OCR](relatorio/figuras/08_ocr_erros.png)

Por isso a **votação ao longo do vídeo** é essencial: o mesmo jogador aparece em muitos quadros, e basta que algumas leituras
boas concordem para o número ser aceito.

### 3.5 Filtro de árbitros

| Versão | Árbitros verdadeiros | Falsos árbitros |
|---|---:|---:|
| Antes (confiança ≥ 0,25) | 266 de 280 | 18 |
| **Depois (confiança ≥ 0,45 e máx. 3 por quadro)** | **262 de 280** | **0** |

Os árbitros reais têm confiança alta e os falsos ficam concentrados em valores baixos, então o limiar os separa bem:

![Confiança das detecções de árbitro](relatorio/figuras/07_hist_conf_arbitro.png)

### 3.6 Vídeo final

<!-- ATUALIZAR esta seção depois de rodar o notebook 08 com o yolo26s (tabela e figura) -->

O vídeo de demonstração ([`videos/saida/video_final.mp4`](videos/saida/video_final.mp4)) junta os três trechos do conjunto
de teste (69 quadros, exibidos a 5 quadros por segundo, em câmera lenta). Cada caixa mostra a classe e a confiança, e cada
jogador mostra o número votado e a ação confirmada.

| Trecho | Quadros | Jogadores rastreados | Com número | Números lidos | Ações confirmadas |
|---|---:|---:|---:|---|---:|
| Celtics x Knicks, jogo 4, Q1 | 30 | 9 | 8 | 3, 8, 9, 25, 32 | 0 |
| Celtics x Knicks, jogo 1, Q1 | 25 | 8 | 5 | 3, 7, 8, 9 | 2 |
| Celtics x Magic, jogo 4, Q1 | 14 | 9 | 9 | 0, 5, 7, 8, 9, 10, 22, 31, 42 | 1 |

![Quadro do vídeo final](relatorio/figuras/09_video_final_trecho3.png)

Na conferência visual, a maioria dos números corresponde aos jogadores reais da série (por exemplo, 42, 7, 5 e 8 no trecho
acima, com um toco do #8 marcado em vermelho). Os erros observados vêm de **troca de ID no rastreamento** (um jogador herda
o número de outro depois de se cruzarem) e de **leitura parcial** de números de dois dígitos.

### 3.7 Análise crítica

**O que funcionou**

- *Fine-tuning* com poucos dados funciona bem para as classes grandes e frequentes: `player`, `referee` e `rim` passam de
  0,7 de mAP50-95 com o `yolo26s`.
- A **análise de erro do baseline** apontou exatamente onde agir. As duas correções (cascata e filtro de árbitros) são
  simples, não exigiram anotação nova e tiveram efeito grande: o recall de número foi de 0 para 0,93 e os falsos árbitros de
  18 para 0.
- A **votação temporal** transforma um OCR fraco por quadro (46%) em uma identificação utilizável no vídeo.

**Limitações**

- **Pouca diversidade de dados:** 21 trechos de um único time mandante. É provável que o desempenho caia em outras arenas,
  uniformes e ângulos de câmera.
- **Teste pequeno:** só 3 trechos de vídeo. Diferenças pequenas de mAP entre modelos (por exemplo, os 0,02 entre `s_640` e
  `n_960`) estão dentro do ruído esperado. Classes de ação têm de 8 a 18 instâncias no teste, então o mAP delas é instável.
- **Ações:** além de raras, são confundidas com `player` comum. `player-layup-dunk` não pôde ser avaliada (0 exemplos em
  validação e teste).
- **Limiar do árbitro escolhido olhando o teste.** O correto seria escolhê-lo na validação. O resultado da seção 3.5 é,
  portanto, otimista.
- **OCR genérico:** o EasyOCR não foi treinado para números de camisa. Metade dos recortes não é lida, e alguns são
  ilegíveis até para uma pessoa.
- **Avaliação do número ponta a ponta:** a comparação v1 × v2 da seção 3.3 usou o detector baseline para encontrar as
  pessoas.
- **Vídeo da demonstração:** foi montado com os quadros amostrados do dataset (~10 por segundo no jogo real), não com o
  vídeo original da transmissão, e o rastreamento sofre com os saltos entre quadros. Não há gabarito de identidade, então a
  correção dos números no vídeo foi conferida apenas visualmente.

### 3.8 Conclusões

Com 654 imagens e uma GPU de 4 GB, foi possível construir um pipeline que detecta jogadores, árbitros, bola e aro com boa
qualidade (mAP50-95 de 0,60 no teste com o YOLO26s), identifica o número da camisa e mostra a jogada anotada em vídeo. O
principal aprendizado foi que **objetos muito pequenos exigem tratamento específico**: com o modelo leve, a detecção em duas
etapas sobre o recorte em resolução cheia resolveu um problema que o detector sozinho não resolvia. Regras simples de
domínio (no máximo 3 árbitros) também eliminaram uma classe inteira de erros.

**Trabalhos futuros**

- Treinar um **classificador de números** próprio (0–99) nos recortes, no lugar do OCR genérico. O tutorial da Roboflow que
  usa o mesmo tipo de dados relata 93% de acurácia com uma ResNet ajustada.
- **Agrupar os jogadores por time** pela cor do uniforme, para desambiguar números iguais nos dois times (por exemplo, dois
  #8 no mesmo trecho).
- Usar **mais dados de ação**, ou um modelo temporal que olhe vários quadros para classificar a ação.
- Rodar sobre o vídeo original da transmissão, com taxa de quadros completa, para melhorar o rastreamento.

---

## 4. Estrutura do repositório

```
├── README.md                  este texto (trabalho escrito)
├── requirements.txt
├── src/
│   ├── pipeline_basquete.py   pipeline de vídeo (detecção, filtro, rastreamento, OCR, votação, desenho)
│   └── numero_cascata.py      dataset e inferência do detector de número em duas etapas
├── notebooks/
│   ├── 01_treino_yolo_basketball.ipynb   exploração do dataset e treino do baseline
│   ├── 03_avaliar_baseline.ipynb         avaliação por classe em validação e teste
│   ├── 04_experimentos.ipynb             yolo26s 640 e yolo26n 960
│   ├── 06_avaliar_ocr.ipynb              anotação manual e acurácia do OCR
│   ├── 07_correcoes_numero_e_arbitro.ipynb  cascata do número e filtro de árbitros
│   └── 08_video_final.ipynb              vídeo de demonstração
├── modelos/                   pesos finais (detector yolo26s e detector de número)
├── ocr/                       gabarito manual e resultado do OCR
├── relatorio/figuras/         figuras usadas neste texto
├── videos/saida/video_final.mp4
├── docs/                      plano, verificação do dataset, ambiente Windows, guia dos notebooks
└── tests/test_logic.py        testes da lógica do pipeline
```

O dataset (`data/`), os recortes gerados (`data_numeros/`) e as pastas de treino (`runs/`) não vão para o repositório por
causa do tamanho. O dataset pode ser baixado no link do Roboflow, e os demais são recriados pelos notebooks.

## 5. Como reproduzir

1. **Ambiente** (Python com `venv`; detalhes para Windows e GPU em [`docs/04_ambiente_windows.md`](docs/04_ambiente_windows.md)):
   ```powershell
   python -m venv C:\venvs\bball
   C:\venvs\bball\Scripts\Activate.ps1
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install -r requirements.txt
   ```
2. **Dataset:** baixar o [basketball-player-detection-3](https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo)
   no formato YOLO e extrair em `data/` (pastas `train/`, `valid/`, `test/` e `data.yaml`).
3. **Notebooks**, nesta ordem (abrir pela pasta `notebooks/`): 01 → 03 → 04 → 07 → 06 → 08.
   O guia completo está em [`docs/05_como_rodar_os_notebooks.md`](docs/05_como_rodar_os_notebooks.md).
4. **Só a demonstração**, com os pesos já treinados:
   ```powershell
   python src/pipeline_basquete.py --weights modelos/detector_yolo26s_640.pt --pesos-numero modelos/numero_yolo26n_320.pt --video videos/entrada/jogada.mp4 --out videos/saida/jogada_anotada.mp4
   ```

Hardware usado: notebook com NVIDIA GeForce GTX 1650 (4 GB), Windows, Python 3.14, Ultralytics 8.4.

## 6. Referências

1. Roboflow. *basketball-player-detection-3* (dataset). Roboflow Universe, licença CC BY 4.0.
   https://universe.roboflow.com/roboflow-jvuqo/basketball-player-detection-3-ycjdo
2. Ultralytics. *Ultralytics YOLO26* (documentação e código). https://docs.ultralytics.com
3. Zhang, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV, 2022.
4. JaidedAI. *EasyOCR*. https://github.com/JaidedAI/EasyOCR
5. Baek, Y. et al. *Character Region Awareness for Text Detection (CRAFT)*. CVPR, 2019.
6. Shi, B.; Bai, X.; Yao, C. *An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its
   Application to Scene Text Recognition (CRNN)*. IEEE TPAMI, 2017.
7. Roboflow Blog. *How to Detect, Track, and Identify Basketball Players with Computer Vision*.
   https://blog.roboflow.com/identify-basketball-players/
8. Maia, H. *Curso de Visão Computacional*, Capítulo 5. https://heltonmaia.com/computervision/chapters/ch5/ch5.html
