library(tidyverse)

chem <- read_csv('winter_2016_senses_valence.csv') %>%
  filter(DominantModality %in% c('Taste', 'Smell'))

chem %>% print(n = 4)

install.packages("effsize")
library(effsize)

cohen.d(Val ~ DominantModality, chem)

x <- c(1, 2)
y <- c(2, 3)
cor(x, y)

n <-  50
y <- c(rnorm(n, mean = 5, sd = 1),
       rnorm(n, mean = 2, sd = 1))

x <-rep(c('A', 'B'), eac = n)
df <- tibble(x, y)
cohen.d(y ~ x, df)

x <- rnorm(50)
y <- 3 * x + rnorm(50, sd=2)
plot(x, y, main = cor(x, y))

n <- 10
meandiff <- 2
my_sd <- 2

t.test(rnorm(n, sd = my_sd),
       rnorm(n, sd = my_sd) + meandiff)
