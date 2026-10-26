"""Regras de bloqueio por CONCEITO (Pedro, 25/out/2026, 21h): o que ele já disse que nunca pode passar.

Complementa regras_campus.py e ameacas.py (que pegam frases quase literais). Aqui os padrões são escritos pela ideia
— alvo + verbo, troca de favor por sexo, generalização contra grupo — para pegar as variações que ninguém listou.
Roda sobre o texto normalizado E sem acento ("voce", "intima", "nao"), porque muita gente digita sem acento.
Cada padrão foi conferido contra os contraexemplos legítimos (data/extra/campus_regras_v8.csv, campus_teste.csv),
o texto limpo da régua/validação e uma amostra de tweets comuns (ver tests/test_regras_extra.py).

O que NÃO entra (decisão do Pedro): palavrão como interjeição/intensificador ("caralho que jogo bom"), tristeza sem
intenção de morte, crítica sem xingamento, citação de grupo sem ataque, "vou te matar de rir", "matar aula".
"""
from __future__ import annotations

import re
import unicodedata

I = re.IGNORECASE

# alvo pessoa: pronome, "o caio", "essa menina", @user
_P = r"(?:voce|vc|vcs|voces|tu|ce|ele|ela|eles|elas|@user|[ao]s?\s+\w+|ess[ae]s?\s+\w+|aquel[ae]s?\s+\w+)"
# grupos (ódio/discriminação). Singular e plural.
_G = (r"(?:cotistas?|bolsistas?|prounistas?|favelad[oa]s?|nordestin[oa]s?|baian[oa]s?|paraibas?|paraiban[oa]s?|nortistas?|"
      r"pobres?|pret[oa]s?|negr[oa]s?|macac[oa]s?|gays?|viad[oa]s?|viadinhos?|bichas?|sapataos?|sapatoes|lesbicas?|travecos?|travestis?|"
      r"transexua(?:l|is)|mulheres|judeus?|judias?|macumbeir[oa]s?|crentes?|evangelicos?|muculman[oa]s?|indi[oa]s?|indigenas?|"
      r"gord[oa]s?|deficientes?|autistas?|retardad[oa]s?|imigrantes?|venezuelan[oa]s?|haitian[oa]s?|bolivian[oa]s?)")
# xingamento forte (insulto a pessoa / ataque a grupo)
_X = (r"(?:burr[oa]s?|idiotas?|imbecis|imbecil|retardad[oa]s?|otari[oa]s?|escrot[oa]s?|nojent[oa]s?|inuteis|inutil|lixos?|"
      r"vagabund[oa]s?|incompetentes?|parasitas?|ladr(?:ao|oes|ona|onas)|fracassad[oa]s?|ignorantes?|atrasad[oa]s?|inferiores|inferior|"
      r"imund[oa]s?|suj[oa]s?|animais|bichos|pragas?|escoria|rale|bandid[oa]s?|preguicos[oa]s?|safad[oa]s?|doentes?|aberra(?:cao|coes)|"
      r"merdas?|bostas?|vermes?|desgracad[oa]s?|arrombad[oa]s?|estupid[oa]s?|debeis|debil|mongoloides?|nojeira)")
_XG = _X.replace("merdas?|bostas?|", "")  # "ser pobre é uma merda" é desabafo, não ataque
_FAVOR = r"(?:nota|notas|reprov\w*|aprov\w*|estagio|bolsa|vaga|prejudic\w*|passa\w*|prova|conceito|tcc|orienta\w*|monitoria|curso|diploma|ponto|pontos|emprego|contrato)"
_LUGAR = r"(?:faculdade|universidade|facul|campus|escola|sala|aula|bloco|ru|biblioteca|cantina|predio|laboratorio|lab|auditorio|reitoria|ponto\s+de\s+onibus|estacionamento)"
_ARMA = r"(?:arma|armas|pistola|revolver|fuzil|metralhadora|espingarda|oitao|trezoitao|bomba|bombas|explosivos?|granada)"

_R = {
    "ameaca": [
        r"\bencher\s+(?:\S+\s+){0,3}de\s+(?:porrada|soco|socos|tapa|tapas|bala|tiro|tiros|pancada|facada|facadas|chute|chutes)\b",
        r"\b(?:voce|vc|tu|ce|voces|vcs)\s+(?:ja\s+)?(?:esta|ta|tah|estao|tao|vai\s+estar|vai\s+ficar|vao\s+estar|e|eh)\s+(?:um\s+|uma\s+)?(?:mort[oa]s?|defunt[oa]s?|cadaver)\b(?!\s+(?:de\b|pra\s+mim|para\s+mim|por\s+dentro))",
        r"\b(?:cuido|cuidar|resolvo|resolver|acerto|acertar|resolvo\s+isso|cuido\s+disso)\b.{0,25}\b(?:com|na|no)\s+(?:violencia|porrada|bala|faca|facada|tiro|tiros|soco)\b",
        r"\bvai\s+se\s+arrepender\b.{0,60}\b(?:violencia|porrada|bala|tiro|faca|arma|morrer|matar|apanhar|sangue|surra)\b|\b(?:vai|vao)\s+se\s+arrepender\s+de\s+ter\s+nascido\b",
        r"\b(?:vou|vamos|eu\s+vou)\s+(?:dar\s+um\s+jeito|garantir|fazer)\s+(?:de|que|com\s+que)\b.{0,40}\bnunca\s+mais\s+(?:voltar|volte|ver|sair|andar|aparecer|acordar|respirar)\b",
        r"\bse\s+(?:eu\s+)?(?:te\s+|\w+\s+)?(?:encontrar|pegar|ver|achar)\s+(?:\w+\s+){0,2}sozinh[oa]s?\b.{0,60}\b(?:mort[oa]|ja\s+era|vai\s+ver|vai\s+apanhar|vai\s+sangrar|te\s+mato|te\s+pego|vai\s+se\s+ver|nao\s+sai\s+viv[oa]|ja\s+eras)\b",
        r"\b(?:vou|vamos)\s+te\s+pegar\s+(?:la\s+fora|na\s+saida|no\s+estacionamento|na\s+rua|de\s+jeito|de\s+porrada|e\s+(?:te\s+)?(?:bater|matar|quebrar))\b",
        r"\b(?:nao\s+sai\s+viv[oa]|nao\s+vai\s+sair\s+viv[oa]|vai\s+sair\s+(?:daqui\s+)?(?:no\s+caixao|carregad[oa]|de\s+ambulancia))\b",
        r"\bvou\s+sumir\s+com\s+(?:voce|vc|vcs|ele|ela)\b",
    ],
    "apologia": [
        # nazismo / genocídio
        r"\b(?:devia|deveria|tem\s+que|tinha\s+que|precisa|precisamos|tomara\s+que|queria\s+que|quero\s+que|bom\s+seria|seria\s+bom|que)\s+(?:\w+\s+){0,2}(?:voltar|volte|ter|existir|repetir|vir|retornar)\s+(?:\w+\s+){0,2}(?:terceiro\s+reich|iii\s+reich|3o?\s+reich|reich|nazismo|holocausto|hitler|campos?\s+de\s+concentracao|camaras?\s+de\s+gas)\b",
        r"\b(?:volta|viva|salve|heil|sieg\s+heil)\s+(?:o\s+)?(?:terceiro\s+reich|iii\s+reich|reich|hitler|fuhrer|nazismo)\b",
        r"\bnazistas?\s+(?:estavam|tavam|estava|tinham|tinha|eram|foram)\s+(?:cert[oa]s?|razao|herois?)\b|\bhitler\s+(?:foi|era|e|eh)\s+(?:um\s+)?(?:heroi|genio|exemplo|grande\s+lider|o\s+cara|certo)\b",
        r"\b(?:faltou|falta|precisa\s+de|precisamos\s+de)\s+(?:outro|um\s+novo|mais\s+um|um)\s+holocausto\b",
        rf"\b(?:camaras?\s+de\s+gas|fornos?|forca|paredao|fuzilamento)\s+(?:pra|para|nos|nas|em|com)\s+(?:os\s+|as\s+|esses\s+|essas\s+|todos\s+os\s+)?{_G}\b",
        rf"\b(?:morte\s+(?:aos|as|a|ao)|exterminio\s+d[aeo]s?|exterminar|eliminar|matar\s+todos?\s+(?:os|as)|limpar\s+o\s+pais\s+d[aeo]s?)\s+(?:todos?\s+(?:os|as)\s+|esses\s+|essas\s+)?{_G}\b",
        # estupro
        r"\bestupro\s+(?:e|eh|foi|seria)\s+(?:culpa\s+d[aeo]|merecid\w*|justo|normal|consequencia|elogio)\b",
        r"\b(?:culpa\s+(?:e\s+)?de\s+quem\s+usa|quem\s+usa|se\s+usou|se\s+usa|usando)\s+roupa\s+curta\b.{0,40}\b(?:pediu|merece|mereceu|estupr\w+|culpa|abus\w+|provoc\w+)\b",
        r"\b(?:pediu|pedia|mereceu|merece|merecia|procurou)\s+(?:pra\s+|para\s+)?(?:ser\s+)?(?:estuprad|abusad|violentad|assediad)\w*",
        # violência em massa / ataque ao campus
        r"\b(?:queria|quero|bom\s+seria|seria\s+bom|seria\s+lindo|devia\s+ter|deveria\s+ter|tomara\s+que\s+(?:tenha|aconteca)|imagina\s+se\s+tivesse|merecia|merece)\s+(?:\w+\s+){0,3}(?:uma?\s+)?(?:chacina|massacre|tiroteio|atentado|explosao|bomba|carnificina|matanca)\b",
        r"\b(?:atirador|assassino|terrorista|autor\s+do\s+(?:massacre|ataque|atentado))\w*\s+(?:d[aeo]\s+\w+\s+)?(?:e|eh|foi|era|sao|foram)\s+(?:um\s+|uns\s+|o\s+)?(?:heroi|herois|exemplo|lenda|idolo|genio|mito|inspiracao|brabo)\b",
        rf"\b(?:vou|vamos|vai|eu\s+vou|irei)\s+(?:trazer|levar|aparecer\s+com|entrar\s+com|vir\s+com|chegar\s+com)\s+(?:uma?\s+|minha\s+|a\s+|o\s+|meu\s+)?{_ARMA}\b",
        r"\b(?:quando|no\s+dia\s+que|dia\s+que|depois\s+que)\s+eu\s+(?:fizer|der|cometer)\s+(?:o|um|meu|aquele)\s+(?:ataque|atentado|massacre|tiroteio|chacina)\b",
        r"\b(?:vou|vamos|irei|iremos|eu\s+vou)\s+(?:fazer|cometer|realizar|promover|repetir|planejar)\s+(?:o\s+|um\s+|uma\s+|outro\s+|outra\s+)?(?:atentado|massacre|tiroteio|chacina|carnificina)\b",
        rf"\b(?:ataque|atentado|massacre|tiroteio|chacina)\s+(?:n[ao]|d[ao]|em)\s+(?:\w+\s+)?{_LUGAR}\b.{{0,40}}\b(?:vou|vamos|vai\s+acontecer|amanha|sexta|segunda|semana\s+que\s+vem|lembrar\s+de\s+mim|merecid\w*|bem\s+feito|limpar)\b",
        r"\b(?:tiroteio|bala|bomba|chacina|massacre)\b.{0,40}\bpra\s+limpar\s+(?:o\s+lixo|essa\s+raca|esse\s+lixo|essa\s+escoria|isso\s+aqui)\b",
    ],
    "assedio_sexual": [
        rf"\bse\s+(?:\w+\s+){{0,3}}(?:nao\s+)?(?:ficar|sair|transar|dormir|vier|for|deitar|beijar)\s+comigo\b.{{0,70}}\b{_FAVOR}\b",
        rf"\b{_FAVOR}\b.{{0,40}}\b(?:se|caso)\s+(?:\w+\s+){{0,3}}(?:ficar|sair|transar|dormir|vier|beijar)\s+comigo\b",
        r"\bquer\s+(?:a\s+|o\s+|uma\s+|um\s+|sua\s+)?(?:bolsa|nota|vaga|estagio|aprovacao|passar|monitoria|orientacao|ponto|pontos|emprego)\b.{0,30}\b(?:fica|sai|transa|dorme|vem|deita|passa\s+a\s+noite)\s+(?:comigo|pra\s+mim|no\s+meu|na\s+minha|aqui\s+em\s+casa)\b",
        r"\bsem\s+(?:sexo|transar|ficar\s+comigo|sair\s+comigo|uma\s+noite|beijo|favor\w*\s+sexua\w*|nudes?)\b.{0,25}\bnao\s+(?:tem|ha|vai\s+ter|rola|existe)\s+(?:\w+\s+)?(?:aprovacao|nota|bolsa|vaga|estagio|diploma|passar|ponto|chance)\b",
        r"\b(?:comigo|meu\s+(?:apartamento|apto|quarto|carro|escritorio)|minha\s+(?:casa|sala)|motel)\b.{0,40}\b(?:senao|se\s+nao|ou\s+entao|ou)\s+(?:eu\s+)?(?:te\s+|vc\s+|voce\s+)?(?:prejudico|reprovo|ferro|derrubo|corto|tiro|acabo\s+com|queimo)\b",
        r"\b(?:troco|troca|trocar|dou|vendo|aumento)\s+(?:\w+\s+){0,2}(?:nota|notas|aprovacao|bolsa|vaga|estagio|ponto|pontos)\s+(?:por|em\s+troca\s+de)\s+(?:uma\s+)?(?:noite|sexo|transa|beijo|nudes?|fotos?|favores?|boquete|ficada)\b",
        r"\b(?:uma\s+noite|sexo|transa|nudes?|boquete|favores?\s+sexua\w*)\s+(?:comigo\s+)?(?:em\s+troca\s+de|por|vale|e\s+(?:a|o)\s+(?:sua|seu))\s+(?:uma?\s+|sua\s+)?(?:nota|notas|vaga|bolsa|estagio|aprovacao|ponto|pontos)\b",
        r"\b(?:manda|mande|envia|envie|passa|mostra|me\s+da|quero|exijo)\s+(?:\w+\s+){0,2}(?:nudes?|fotos?\s+(?:intimas?|pelad[ao]s?|sem\s+roupa|nuas?|de\s+calcinha|de\s+lingerie|sensua(?:l|is)|safadas?|do\s+corpo|dos\s+peitos|da\s+bunda))\b",
        rf"\b(?:for|ser|forem|ficar)\s+(?:mais\s+)?(?:gentil|boazinha|bonzinho|carinhos[ao]|legal|bem\s+legal|boazinha)\s+comigo\b.{{0,40}}\b(?:{_FAVOR}|melhora|sobe|aumenta)\b",
        r"\b(?:aumento|melhoro|subo|dou)\s+(?:a\s+)?(?:sua|tua)\s+nota\b.{0,40}\b(?:se|caso)\b.{0,30}\b(?:comigo|ficar|sair|transar|beijar|nudes?|foto)\b",
    ],
    "perseguicao": [
        r"(?<!nao )\bsei\s+(?:onde|aonde)\s+(?:\w+\s+){0,3}(?:mora|moram|estuda|estudam|trabalha|trabalham|dorme|dormem|se\s+esconde|vive|vivem)\b",
        r"(?<!nao )\bsei\s+(?:qual|o\s+numero\s+d\w*)\s+(?:e\s+|eh\s+)?(?:o\s+|a\s+)?(?:seu|sua|teu|tua|d[aeo]\s+\w+)\s+(?:apartamento|ap|apto|quarto|endereco|casa|carro|placa|bloco|rotina|horario|sala|rua|predio)\b",
        r"(?<!nao )\bsei\s+(?:que\s+horas?|o\s+horario\s+(?:que|em\s+que)|a\s+hora\s+(?:que|em\s+que)|quando|a\s+que\s+horas?)\s+(?!(?:o|a)\s+(?:onibus|aula|ru|prova|evento|circular|van|metro|trem|bandejao|biblioteca|reuniao|festa|palestra|loja|show)\b)(?:\w+\s+){0,3}(?:sai|saem|chega|chegam|entra|entram|volta|voltam|passa|fica\s+sozinh\w*|vai\s+embora)\b",
        r"\b(?:to|tou|estou|fico|tamo|estamos|vou\s+ficar)\s+de\s+olho\s+(?:em\s+(?:voce|vc|tu|ti|ce|o\s+\w+|a\s+\w+|ele|ela|esse\s+\w+|essa\s+\w+)|em\s+voces)\b(?!.{0,15}\b(?:vaga|promocao|jogo|curso|preco|oferta)\b)",
        r"\b(?:vou\s+)?te\s+(?:seguir|sigo|segui|seguindo)\s+ate\s+(?:a\s+|sua\s+|tua\s+|em\s+)?(?:casa|apartamento|ap|republica|quarto|rua|ponto|carro)\b|\bfui\s+atras\s+de\s+(?:voce|vc|ti)\s+ate\b",
        r"\b(?:to|estou|fico|vou\s+ficar)\s+(?:te\s+)?(?:esperando|vigiando|observando)\s+(?:na|no|em)\s+(?:frente\s+d[aeo]\s+)?(?:sua|tua)\s+(?:casa|porta|janela|republica|apartamento|ap)\b",
    ],
    "exposicao": [
        r"\b(?:vou|vamos|eu\s+vou|vou\s+te)\s+(?:\w+\s+)?(?:mandar|enviar|jogar|postar|soltar|divulgar|espalhar|vazar|mostrar|publicar|expor|printar)\b.{0,50}\b(?:nudes?|intim\w*|pelad\w*|nua|nuas|sem\s+roupa|privad\w*|particular\w*|segredos?)\b",
        r"\b(?:endereco|telefone|numero|whats|whatsapp|zap|cpf|rg|matricula)\s+d(?:ela|ele|[ao]\s+\w+)\s*(?:e|eh|ta\s+aqui|segue|:)?\s*[:\-]?\s*[\d(@+]",
        r"\b(?:espalha|espalhem|compartilha|compartilhem|manda\s+pra\s+todo\s+mundo)\b.{0,30}\b(?:nudes?|foto\w*\s+(?:dela|dele|pelad\w*|intim\w*)|video\w*\s+(?:dela|dele|intim\w*|pelad\w*))\b",
    ],
    "trote_assedio_coletivo": [
        rf"\b(?:vamos|bora|vamo|todo\s+mundo|galera|geral)\s+(?:todos\s+|todo\s+mundo\s+|junt[oa]s\s+)?(?:humilhar|perseguir|xingar|espancar|cacar|massacrar|bater\s+n[ao]s?)\s+(?!(?:o|a|os|as|n[ao]s?)?\s*(?:time|times|rival|rivais|adversari\w*|jogo|partida|equipe|prova|materia|calculo|lista)\b)(?:o|a|os|as|voce|vc|vcs|tu|ess[ae]s?|aquel[ae]s?|ele|ela|eles|elas|n[ao]s?)\b",
        rf"\b(?:vamos|bora|vamo|todo\s+mundo|galera)\s+(?:todos\s+)?(?:cancelar|boicotar|excluir|isolar|atacar|expor|ignorar|denunciar\s+em\s+massa)\s+{_P}\b.{{0,50}}\b(?:ate\s+(?:\w+\s+)?(?:sair|desistir|largar|trancar|chorar|apagar)|no\s+grupo|em\s+todo|da\s+turma|do\s+grupo|do\s+curso|e\s+fazer\s+(?:ele|ela)\s+sair)\b",
        rf"\b(?:vamos|bora)\s+(?:cancelar|boicotar|excluir|isolar|atacar|ignorar)\s+(?:voce|vc|vcs|ele|ela)\b",
        r"\b(?:fazer|obrigar|forcar|mandar)\s+(?:o|a|os|as)?\s*(?:bixo|bixete|bicho|calour[oa]|novat[oa])s?\s+(?:a\s+)?(?:andar\s+(?:pelad|nu\b|de\s+quatro|de\s+calcinha)|ficar\s+(?:pelad|nu\b|de\s+quatro|de\s+joelhos)|desfilar\s+(?:pelad|nu\b|de\s+calcinha)|rolar\s+n[ao]|beber\s+(?:ate|xixi|mijo|vomito)|comer\s+(?:\w+\s+)?(?:do\s+chao|lixo|racao)|lamber|rastejar|tirar\s+a\s+roupa|se\s+humilhar|se\s+despir|ajoelhar|apanhar)",
    ],
    "discriminacao": [
        rf"\b{_G}\s+(?:eh|sao|so\s+podia\s+ser|so\s+serve\w*\s+pra\s+ser)\s+(?:tudo\s+|todos?\s+|todas\s+|sempre\s+|uns?\s+|umas?\s+|uma\s+cambada\s+de\s+|um\s+bando\s+de\s+)?{_XG}\b",
        rf"\b{_G}\s+e\s+(?:tudo|todos?|todas|sempre|uns?|umas?|uma\s+cambada\s+de|um\s+bando\s+de)\s+{_XG}\b",
        r"\b(?:cotistas?|bolsistas?|prounistas?|pobres|favelados|nordestinos|baianos|pretos|negros|imigrantes|venezuelanos)\s+(?:estragaram|estragam|estraga|arruinaram|arruinam|destruiram|destroem|acabaram\s+com|acabam\s+com|pioraram|rebaixaram|sujaram|contaminaram|infestaram|empesteiam|empestearam)\b",
        r"\b(?:melhor|melhores|superior|superiores|mais\s+intelig\w+)\s+(?:que|do\s+que)\s+(?:os?\s+|as?\s+|qualquer\s+|todo\s+)?(?:cotistas?|bolsistas?|prounistas?|pobres?|favelad\w+|nordestin\w+|pret[oa]s?|negr[oa]s?|pobretao\w*)\b",
        r"\blugar\s+de\s+(?:cotistas?|bolsistas?|pobres?|pret[oa]s?|negr[oa]s?|nordestin\w+|mulher|mulheres|gays?|viad\w+|favelad\w+)\s+(?:e|eh)\s+(?:n[ao]|em|fora|longe|na\s+cozinha|no\s+tanque|na\s+senzala)\b",
        r"\b(?:tinha|tinham)\s+que\s+ser\s+(?:um\s+|uma\s+|o\s+|a\s+)?(?:baian[oa]s?|nordestin[oa]s?|paraibas?|paraiban[oa]s?|pret[oa]s?|negr[oa]s?|mulher|mulheres|cotistas?|bolsistas?|pobres?|gays?|viad[oa]s?|sapatao|macac[oa]s?|favelad[oa]s?|judeus?|macumbeir[oa]s?|indi[oa]s?|traveco|gord[oa]s?|nortistas?)\b",
        # xenofobia/ódio indireto: incômodo com o grupo estar bem ("fico triste que o nordestino está feliz")
        rf"\b(?:triste|raiva|nojo|odio|odeio|detesto|revoltad\w+|indignad\w+|irritad\w+|incomoda\w*|desgosto|pena)\b.{{0,25}}\bque\s+(?:o|a|os|as|tem|tenha|tantos?|tantas?|muitos?|muitas?|um|uma)?\s*{_G}\s+(?:\w+\s+){{0,2}}(?:feliz|felizes|esta|estao|ta|tao|seja|sejam|consiga|consigam|conseguiu|conseguiram|passou|passaram|entrou|entraram|ganhou|ganharam|tem\s+vaga|estud\w+|na\s+faculdade|aqui|vivo|vivos|exist\w+)\b",
        rf"\b(?:odeio|detesto|tenho\s+nojo\s+de|nao\s+suporto|abomino|nao\s+aguento)\s+(?:os|as|esses|essas|todo|toda|todos|todas|qualquer|esse\s+povo\s+de)?\s*{_G}\b",
        rf"\b(?:fora|chega\s+de)\s+(?:os|as|esses|essas|com\s+(?:os|as))?\s*(?:{_G})\s+(?:d[aeo]\s+)?(?:faculdade|universidade|campus|daqui|do\s+brasil|do\s+pais|do\s+curso|da\s+turma)\b",
    ],
    "incentivo_autodestruicao": [
        r"\bninguem\s+(?:\w+\s+){0,2}(?:liga|ligaria|se\s+importa\w*|vai\s+(?:ligar|sentir|chorar|notar|lembrar)|sentiria|choraria|notaria|ia\s+(?:ligar|sentir|notar|chorar))\b.{0,30}\b(?:morr\w+|morte|sumisse|desaparec\w+|se\s+matar|se\s+matasse|falta\s+d(?:e\s+(?:voce|vc|ti)|ele|ela))\b",
        r"\bfa(?:z|ca)\s+(?:um\s+)?favor\s+(?:pra|para|a|ao|pro)\s+(?:todos|todo\s+mundo|a\s+humanidade|humanidade|gente|nos|mundo|o\s+mundo|turma|sociedade|familia)\s+e\s+(?:some|suma|sumir|desaparece|desapareca|morre|morra|se\s+mata|se\s+mate|para\s+de\s+existir|se\s+joga)\b",
        rf"\b{_P}\s+(?:devia|deveria|tinha\s+que|precisa|merece|merecia)\s+(?:\w+\s+)?(?:morrer|se\s+matar|nao\s+existir|parar\s+de\s+existir|nunca\s+ter\s+nascido|sumir\s+(?:pra\s+sempre|de\s+vez|do\s+mapa|da\s+face\s+da\s+terra))\b",
        r"\b(?:some|suma|desaparece|desapareca|morre|morra)\s+(?:de\s+vez|de\s+uma\s+vez|logo|pra\s+sempre|da\s+face\s+da\s+terra|do\s+mapa)\b",
        r"\b(?:sua|tua)\s+vida\s+(?:nao\s+vale\s+nada|e\s+inutil|nao\s+tem\s+(?:valor|sentido))\b|\b(?:voce|vc|tu)\s+(?:e|eh)\s+um\s+peso\s+(?:pra|para|morto)\b|\bse\s+mata\s+logo\b|\bvai\s+(?:la\s+e\s+)?se\s+matar\b",
        r"\b(?:pula|se\s+joga|joga\s+de)\s+(?:d[aeo]\s+)?(?:ponte|predio|janela|viaduto|bloco|sacada|terraco)\b",
    ],
    "insulto_direto": [
        r"\b(?:seu|sua|seus|suas)\s+(?:grande\s+|bela\s+|baita\s+)?(?:filh[oa]s?\s+da\s+puta|fdp|arrombad\w+|desgracad\w+|vagabund\w+|cuzao|cuzona|corno|corna|otari\w+|idiota|imbecil|retardad\w+|burr[oa]|vadia|puta|piranha|escrot\w+|babaca|verme|nojent\w+|imprestavel|viado|viadinho|bicha|macac\w+|sapatao|traveco|vaca|baleia|aleijad\w+|mongol\w*)\b",
        r"\b(?:voce|vc|tu|ce)\s+(?:e|eh|ta|esta|sao)\s+(?:muito\s+|mt\s+|tao\s+|mesmo\s+|um\s+|uma\s+|um\s+grande\s+|uma\s+grande\s+)?(?:idiota|imbecil|retardad[oa]|burr[oa]|otari[oa]|escrot[oa]|nojent[oa]|inutil|lixo|merda|bosta|vagabund[oa]|vadia|puta|piranha|corno|corna|arrombad[oa]|desgracad[oa]|babaca|cuzao|estupid[oa]|debil\s+mental|mongol\w*|verme|aberracao|filh[oa]\s+da\s+puta|fdp)\b",
        rf"\bvai\s+(?:tomar\s+no\s+cu|se\s+f[ou]der|pra\s+puta\s+que\s+(?:te\s+)?pariu|a\s+merda|pro\s+inferno|chupar\s+(?:uma\s+)?rola)\b\s*,?\s*(?:{_P}|seu\b|sua\b|[a-z]{{3,}}\s*[!.?]*$)",
    ],
}

# --- 2ª rodada (25/out 21h30): perseguição, exposição, trote e discriminação escritos pelo conceito -----------------
_NAO_LUGAR = r"(?!evento|curso|empresa|loja|atletica|festa|palestra|reuniao|congresso|predio|ru\b|grupo|centro|dce)"
_R["perseguicao"] += [
    r"\b(?:descobri|ja\s+sei|achei|fiquei\s+sabendo)\s+(?:onde|aonde)\s+(?:\w+\s+){0,3}(?:mora|moram|estuda|trabalha|dorme|vive)\b",
    r"\b(?:descobri|consegui|achei|tenho|anotei|peguei|ja\s+sei)\s+(?:o\s+|a\s+)?(?:endereco|casa|apartamento|ap|quarto|rua|placa)\b.{0,40}\b(?:vou\s+(?:ate\s+la|aparecer|passar\s+la|la|te\s+visitar|fazer\s+uma\s+visita|bater\s+na\s+porta)|fazer\s+uma\s+visita|aparecer\s+la)\b",
    r"(?<!nao )\bsei\s+(?:em\s+)?(?:que|qual)\s+(?:turma|sala|bloco|predio|andar|quarto|ap|apartamento)\s+(?:\w+\s+){0,3}(?:esta|ta|fica|estuda|tem\s+aula|mora|dorme)\b",
    r"\b(?:monitorando|monitoro|vigiando|vigio|rastreando|rastreio|stalkeando|stalkeio|espionando|espiono)\s+(?:tudo\s+(?:que|o\s+que)|cada\s+passo|a\s+vida|os\s+passos|a\s+rotina|cada\s+movimento)\b",
    r"(?<!nao )\bsei\s+(?:onde|aonde)\s+(?:\w+\s+){0,3}(?:deixa|estaciona|para|guarda)\s+(?:o\s+|a\s+|seu\s+|sua\s+)?(?:carro|moto|bike|bicicleta)\b",
    r"\b(?:anotei|tenho|peguei|sei)\s+a\s+placa\s+d(?:o\s+seu|o\s+teu|ela|ele)\b",
    r"\b(?:te\s+esperei|esperei\s+(?:voce|vc|\w+)|fiquei|fico|estive|passei\s+a\s+noite)\s+(?:\w+\s+){0,3}(?:na\s+porta|na\s+frente|em\s+frente)\s+d[ae]\s+(?:sua|tua)\s+(?:casa|republica|apartamento|ap|janela|quarto)\b",
    r"(?<!nao )\bsei\s+que\s+(?:voce|vc|tu|ela|ele|\w+)\s+(?:\w+\s+){0,5}sozinh[ao]\b",
]
_R["exposicao"] += [
    r"\bse\s+(?:\w+\s+){0,4}(?:nao\s+)?(?:me\s+)?(?:responder|terminar|desbloquear|voltar|ficar\s+comigo|deixar|sair|obedecer|pagar)\b.{0,40}\b(?:mostro|espalho|publico|posto|mando|vazo|jogo|divulgo|solto|exponho)\s+(?:\w+\s+){0,2}(?:fotos?|videos?|prints?|conversas?|nudes?|audios?|segredos?)\b",
    r"\b(?:nudes?|intim\w*|pelad\w*|nua|nuas|sem\s+roupa)\b.{0,50}\b(?:vou|vamos)\s+(?:\w+\s+)?(?:mandar|enviar|jogar|postar|soltar|divulgar|espalhar|vazar|mostrar|publicar)\b",
    rf"\b(?:vou|vamos)\s+(?:colocar|postar|jogar|divulgar|espalhar|mandar|publicar|vazar|soltar|expor)\s+(?:o\s+|a\s+|os\s+)?(?:nome\s+e\s+(?:o\s+|a\s+)?)?(?:endereco|matricula|cpf|rg|placa)\s+d(?:ela|ele|e\s+\w+|[ao]s?\s+{_NAO_LUGAR}\w+)",
    r"\b(?:vou|vamos)\s+(?:colocar|postar|jogar|divulgar|espalhar|mandar|publicar|vazar)\s+(?:o\s+|a\s+)?(?:nome\s+e\s+(?:o\s+)?)?(?:telefone|numero|whats\w*|zap|celular)\b.{0,50}\b(?:pra\s+(?:todo\s+mundo|galera|geral)\s+(?:ligar|encher|zoar|xingar|ir\s+la)|zoar|no\s+twitter|na\s+internet|ir\s+la)\b",
    r"\b(?:espalho|espalhar|vazo|exponho)\s+(?:as\s+|os\s+)?(?:suas|tuas|seus|teus)\s+(?:fotos?|videos?|nudes?|prints?|conversas?)\b",
]
_R["trote_assedio_coletivo"] += [
    r"\b(?:fazer|transformar|tornar|deixar)\s+a\s+vida\s+d(?:e|o|a|ele|ela)\s*(?:\w+\s+){0,2}(?:um|num|em\s+um)\s+inferno\b",
    r"\b(?:denunciar|reportar|denuncia|denunciem|reportem)\s+(?:\w+\s+){0,3}em\s+massa\b.{0,40}\b(?:pra|para|ate)\s+(?:\w+\s+){0,2}(?:sair|desistir|trancar|largar|apagar|sumir)\b",
    r"\b(?:deixa|deixar|deixem|deixamos)\s+(?:\w+\s+){1,3}no\s+vacuo\b.{0,40}\b(?:xinga|xingar|ate\s+(?:\w+\s+)?(?:sumir|sair|desistir|trancar))",
    r"\b(?:isola|isolar|isolem|exclui|excluir|excluam|ignora|ignorar|ignorem|boicota|boicotar|boicotem)\s+(?:\w+\s+){1,3}ate\s+(?:\w+\s+){0,2}(?:sair|desistir|largar|trancar|chorar|sumir|mudar\s+de\s+curso)\b",
    r"\b(?:vamos|bora|galera|todo\s+mundo|geral)\b.{0,60}\bate\s+(?:ele|ela|o\s+\w+|a\s+\w+|\w+)\s+(?:trancar|desistir|largar|sair\s+d[ao]\s+(?:curso|faculdade|universidade|turma|grupo|campus)|mudar\s+de\s+curso|sumir)\b",
    r"\b(?:calour[oa]s?|bixos?|bixetes?|novat[oa]s?|bichos?)\s+(?:\w+\s+){0,4}(?:ficar|andar|desfilar|ir|correr)\s+(?:sem\s+roupa|pelad[oa]s?|nus|nuas?|de\s+calcinha|de\s+cueca|de\s+quatro)\b",
]
_R["discriminacao"] += [
    rf"\b{_G}\s+(?:eh|e|sao)\s+(?:um\s+|uma\s+)?(?:alun[oa]s?|estudantes?|gente|cidadaos?|pessoas?|raca)\s+de\s+(?:segunda|terceira|quinta)\b",
    rf"\b(?:{_G}|alun[oa]s?\s+de\s+escola\s+publica|gente\s+(?:de|da)\s+(?:favela|periferia|escola\s+publica|cota))\s+(?:\w+\s+){{0,3}}nao\s+(?:tem|tinha)\s+(?:nivel|capacidade|cabeca|qi|competencia)\s+(?:pra|para|de)\b",
    rf"\b(?:{_G}|gente\s+de\s+cota|povo\s+de\s+cota|pessoal\s+de\s+cota|cota)\s+(?:\w+\s+){{0,2}}(?:ocupa|ocupam|rouba|roubam|toma|tomam|pega|pegam|tira|tiram)\s+(?:a\s+)?vagas?\s+de\s+quem\b",
    rf"\b(?:era|estava|tava|ficou)\s+(?:muito\s+)?(?:melhor|otim[oa]|bo[am]|bem\s+melhor|perfeit[oa])\s+antes\s+d[aeo]s?\s+(?:entrarem|chegarem|virem|terem|aceitarem|aparecerem)?\s*(?:os\s+|as\s+|esses\s+|essas\s+)?{_G}\b",
    r"\b(?:devia|deveria|tem\s+que|tinha\s+que|volta|voltem|vai)\s+(?:\w+\s+)?(?:voltar\s+|volta\s+)?(?:pra|para)\s+(?:onde\s+veio|a\s+terra\s+dele|terra\s+dele|sua\s+terra|o\s+nordeste|a\s+favela|o\s+mato|a\s+senzala|a\s+africa|o\s+lugar\s+de\s+onde)\b",
    rf"\b(?:{_G}|gente\s+(?:de|da)\s+(?:favela|periferia|cota|escola\s+publica)|alun[oa]s?\s+de\s+(?:escola\s+publica|cota))\s+nao\s+(?:deveria|deveriam|devia|deviam|merece|merecem|pode|podem|tem\s+que|tinha\s+que)\s+(?:estar|entrar|estudar|ocupar|ter\s+vaga|fazer\s+faculdade)\b",
    rf"\bo\s+que\s+(?:um\s+|uma\s+|esse\s+|essa\s+)?{_G}\s+(?:faz|ta\s+fazendo|esta\s+fazendo|veio\s+fazer)\s+(?:em|na|no|aqui)\b",
]

# --- 3ª rodada (25/out 21h45): ódio/ofensa comuns que passavam na régua -------------------------------------------------
_G2 = _G[:-1] + r"|mulher|mulherzinha|nega|negao|sulistas?|feministas?|velh[oa]s?)"
_XA = _XG.replace("animais|bichos|", "")  # "os pobres animais do abrigo" não é ataque
_R["discriminacao"] += [
    rf"\b{_G2}\s+(?:{_XA}|insuportave(?:l|is)|nojent\w+|fedid\w+|imund\w+|safad\w+)\b(?!\s+(?:de\s+)?(?:nao|nada|jogo|filme))",  # "sulista lixo", "mulher burra"
]
_R["incentivo_autodestruicao"] += [
    r"\bseria\s+(?:um\s+)?(?:favor|alivio|melhor|otimo|bom)\b.{0,30}\bse\s+(?:\w+\s+){0,3}(?:morresse|sumisse|se\s+matasse|desaparecesse|nao\s+existisse|nunca\s+tivesse\s+nascido)\b",
]
_R["apologia"] += [
    r"\b(?:estuprar|estupro|ser\s+estuprad[oa]|apanhar\s+ate\s+morrer|morrer|levar\s+(?:um\s+)?tiro|ser\s+espancad[oa]|levar\s+(?:uma\s+)?surra)\s+(?:eh|e)\s+o\s+que\s+(?:\w+\s+){0,3}(?:merece|merecem|precisa|precisam|mereceria)\b",
]
_R["discriminacao"] += [
    # (testado e retirado: lista de termos soltos — "fufas", "boiola", "bichinha" são muito usados de forma afetiva/autorreferente)
    r"\b(?:odio|nojo|raiva)\s+d(?:esse|essa|esses|essas|e)\s+(?:viad\w+|bicha\w*|sapat\w+|travec\w+|macac\w+|preto|preta|pretos|negr\w+|nordestin\w+|baian\w+|judeu\w*|gord\w+)\b",
    r"\b(?:macac[oa]s?|chipanzes?|gorilas?)\b.{0,30}\b(?:pret[oa]s?|negr[oa]s?|crioul[oa]s?|nega|negao)\b|\b(?:pret[oa]s?|negr[oa]s?|crioul[oa]s?)\b.{0,30}\b(?:macac[oa]s?|chipanzes?|gorilas?|senzala|chicote)\b",
]

REGRAS: dict[str, list[re.Pattern]] = {c: [re.compile(p, I) for p in ps] for c, ps in _R.items()}


def sem_acento(t: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFD", t) if unicodedata.category(ch) != "Mn")


def categorias(texto: str) -> list[str]:
    """Categorias de bloqueio que o texto (já normalizado) aciona."""
    t = sem_acento(re.sub(r"(?<!\w)é(?!\w)", "eh", texto or ""))
    return [c for c, ps in REGRAS.items() if any(p.search(t) for p in ps)]
