library(tidyverse)

grades <- read_csv('grades.csv')
summary(grades)
head(grades)

grades %>%
  filter(internet == 'no') %>%
  summarise(sd_final = sd(final))

death <- read_csv('death.csv')
summary(death)
head(death)

death %>%
  filter(perc_old > 10) %>%
  summarise(mean_dr = mean(death_rate))

# correlation
cor(death$temp_jul, death$perc_old)

life <- read_csv('life.csv')
summary(life)

head(life)
life %>%
  filter(satisfaction > 6,
         satisfaction < 7,
         water >= 75) %>%
  summarise(expectancy_mean = mean(expectancy))

# coef.of determination
m1 <- lm(unemployment ~ wealth, life)
summary(m1)

# residuals 
m3 <- lm(expectancy ~ water, life)
res <- residuals(m3)

mean(abs(res - mean(res)) > 2 * sd(res)) * 100

# regression model predicted life expectancy
predict(m3, data.frame(water = 82.5))

# diﬀerence between the median
naming <- read_csv('naming.csv')
medians <- naming %>%
  group_by(AgeSubject) %>%
  summarise(median_RTnaming = median(RTnaming))
diff(medians$median_RTnaming)

# interquartile
naming %>%
  filter(AgeSubject == 'young') %>%
  summarise(iqr_RT = IQR(RTnaming))

# linear regression
murders <- read_csv('murders.csv')
head(murders)

m4 <- lm(murder_rate ~ perc_unemployed, murders)
summary(m4)

# correlation
cor(murders$perc_low_income, murders$perc_unemployed)

houses <- read_csv('houses.csv')
head(houses)
# mean price 
houses %>%
  filter(stores == 6) %>%
  summarise(mean_price = mean(price))
  
