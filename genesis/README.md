# VZYN Genesis V3 — Workspace

## Objetivo
Modelo Pythia 160M Step 0, arquitetura e tokenizador intactos, com pré-treino PT-BR em uma cópia independente. O hub não oferece o modelo cru. Aumentar qualidade requer dados, computação e avaliação; não é equivalente a um assistente de fronteira.

## Treinamento
* [Notebook de linguagem](https://colab.research.google.com/github/smarianasouzadasilva96-stack/TUTAN-AI/blob/main/treinar_genesis.ipynb): GPU, Drive, pré-treino, loss, SFT opcional, DPO opcional, exportação.
* Pré-treino: [Madras1/corpus-ptbr-v1](https://huggingface.co/datasets/Madras1/corpus-ptbr-v1), ODC-BY, fonte de textos brasileiros e sintéticos. O script resolve e fixa a revisão do corpus na primeira execução.
* Instruções: [cnmoro/GPT4-500k-Augmented-PTBR-Clean](https://huggingface.co/datasets/cnmoro/GPT4-500k-Augmented-PTBR-Clean), MIT, tarefas gerais traduzidas, mais exemplos autorais em personalidade.jsonl. As fontes externas são datasets, não APIs de geração usadas em tempo de execução. Para melhorar programação, adicione arquivos JSONL próprios de pergunta/resposta com códigos previamente testados.
* DPO: pares autorais de preferências. Seis pares iniciais são demonstração, não validação de alinhamento. Amplie e avalie antes de uso público.
* Notebook visual: [treinar_visual.ipynb](https://colab.research.google.com/github/smarianasouzadasilva96-stack/TUTAN-AI/blob/main/treinar_visual.ipynb). Treina uma rede de difusão própria a partir de ruído com legendas. Saídas experimentais 64×64; vídeo de 5s a 24fps por interpolação de 12 quadros neurais. Sem geradores externos.

## Executar
```sh
git pull
python -m pip install -r requirements-genesis.txt
python -m uvicorn genesis_server:app --host 127.0.0.1 --port 8000
```
Extraia o ZIP de linguagem em models; copie checkpoints visuais para models/genesis-image.pt e models/genesis-video.pt. A API também lê models/vzyn-pt de versões anteriores; selecione um checkpoint treinado. Abra http://127.0.0.1:8000 ou conecte via GitHub Pages. Para uso remoto, configure VZYN_API_KEY no servidor, HTTPS e limites de tráfego; não exponha a API de GPU sem proteção.

Pesquisa utiliza DDGS para consultar resultados públicos e filtros de domínio. Não acessa conteúdos privados nem garante que uma fonte seja oficial. O site mostra os links retornados; o modelo pode errar ao interpretá-los.

### Identidade
Direto, criativo, técnico, linguagem PT-BR natural e adaptável; código completo e verificação quando aplicável; honestidade sobre incerteza; humor e informalidade naturais. Modos: conversa, código, explicação verificável, SFT, DPO e segurança defensiva. Treinamento e prompts influenciam comportamento, mas não garantem aderência perfeita.
