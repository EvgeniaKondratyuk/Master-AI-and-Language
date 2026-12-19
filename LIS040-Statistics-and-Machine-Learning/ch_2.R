# Tidyverse 
install.packages('tidyverse')
library(tidyverse)
nettle <- read.csv('nettle_1999_climate.csv')
nettle <- as_tibble(nettle)
nettle
nettle <- read_csv('nettle_1999_climate.csv')
nettle
x <- read_delim('example_file.txt', delim = '\t')
x
y <- read.delim('example_file.txt')
y
str(y)
str(x)

# dplyr

filter(nettle, Langs > 500)
filter(nettle, Country == 'Nepal')
select(nettle, Langs, Country)
select(nettle, -Country)
select(nettle, Area:Langs)
nettle <- rename(nettle, Pop = Population)
nettle

# to mutate
nettle <- mutate(nettle, Lang100 = Langs / 100)
nettle
arrange(nettle, Langs) # ascending
arrange(nettle, desc(Langs)) # descending

# ggplot

ggplot(nettle) +
  geom_point(mapping = aes(x = MGS, y = Langs))

ggplot(nettle, aes(x = MGS, y = Langs)) +
  geom_point()

ggplot(nettle, aes(x = MGS, y = Langs, label = Country)) +
  geom_text()

ggsave('nettle.png', width = 8, height = 6)

# create plots and save them in plot1 and plot2:

plot1 <- ggplot(nettle) +
  geom_point(mapping = aes(x = MGS, y = Langs))
plot2 <- ggplot(nettle,
                aes(x = MGS, y = Langs, label = Country)) +
  geom_text()
# to plot double plot:

library(gridExtra)
grid.arrange(plot1, plot2, ncol = 2)

# Piping with magrittr %>%

nettle %>% # filters data on MGS > 8
  filter(MGS > 8) %>%
  ggplot(aes(x = MGS, y = Langs, label = Country)) +
  geom_text()

icon <- read_csv('perry_winter_2017_iconicity.csv')
mod <- read_csv('lynott_connell_2009_modality.csv')

icon
icon <- select(icon, Word, POS, Iconicity)
icon
range(icon$Iconicity)

ggplot(icon, aes(x = Iconicity)) +
  geom_histogram(fill = 'peachpuff3') +
  geom_vline(aes(xintercept = 0), linetype = 2) +
  theme_minimal()

mod
mod %>% print(width = Inf) # to display as many columns as there are
mod %>% print(n = Inf) # to display rows 'n'
mod <- select(mod, Word, DominantModality:Smell)
mod
mod <- rename(mod, Modality = DominantModality)
mod$Modality
sample_n(mod, 4) # shows 4 random rows, use repeadetly
both <- left_join(icon, mod)
both <- filter(both,
               POS %in% c('Adjective', 'Verb', 'Noun'))
both
ggplot(both,
       aes(x = Modality, y = Iconicity, fill = Modality)) +
  geom_boxplot() + theme_minimal()

both %>% filter(!is.na(Modality)) %>%
  ggplot(aes(x = Modality, y = Iconicity,
             fill = Modality)) +
  geom_boxplot() + theme_minimal()

both %>% count(Modality)

both %>% count(Modality) %>%
  filter(!is.na(Modality)) %>%
  ggplot(aes(x = Modality, y = n, fill = Modality)) +
  geom_bar(stat = 'identity') + theme_minimal()

both %>% filter(!is.na(Modality)) %>%
  ggplot(aes(Modality, fill = Modality)) +
  geom_bar(stat = 'count') + theme_minimal()





