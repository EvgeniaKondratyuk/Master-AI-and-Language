# summary in statistics

# generate 50 random uniformly distributed numbers (default range 0:1):
x <- runif(50)
x
x <- runif(50, min = 2, max = 6)
head(x) 

hist(x, col = 'steelblue')
x <- rnorm(50)
hist(x, col = 'steelblue') 
abline(v = mean(x), lty = 2, lwd = 2) # vertical line at the mean

x <-rnorm(50, mean = 5, sd = 2)
mean(x)
sd(x)
quantile(x)
quantile(x, 0.16) # to assess the 16%
quantile(x, 0.84) # to assess the 84%
quantile(x, 0.975) # to asses the 97.5%
mean(x) - sd(x)
mean(x) + sd(x)
#2.5th percentile
quantile(x, 0.025)
mean(x) + 2 * sd(x) # should correspond to M - 2 * SD

hist(rnorm(n = 20))

# emotional valence rating

library(tidyverse)
war <- read_csv('warriner_2013_emotional_valence.csv')
war
range(war$Val)
filter(war, Val == min(Val) | Val == max(Val))

filter(war, Val %in% range(Val))
arrange(war, Val)










